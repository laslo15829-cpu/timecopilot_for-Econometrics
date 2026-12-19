"""Evaluation of the variance target: QLIKE against EWMA on one-day-ahead
forecasts (rolling re-estimation), Diebold-Mariano and MCS, VaR/ES, VaR
backtest, report and plot.

The models are used only through the VolatilityForecaster contract:
`forecast`, `fits_` and `one_step_variance`.
"""

import multiprocessing
import re
import time

import numpy as np
import pandas as pd
from utilsforecast.evaluation import evaluate

from ..forecaster import TimeCopilotForecaster
from ..models.utils.design import Design
from . import estimation
from .measures import (
    add_risk_columns,
    backtest_summary,
    check_no_nan,
    describe_fits,
    dm_summary,
    error_table,
    looks_like_prices,
    mcs_summary,
    mean_path,
    qlike,
    qlike_pointwise,
    tail_factors,
    variance_diagnostics,
    variance_error_tests,
    verdict,
)

BASELINE = "EWMA"
METRIC = "QLIKE"
KEYWORDS = r"(?i:volatilit|variance|garch|value.at.risk|expected.shortfall)|\bVaR\b"
"""Words that name the variance target in a query."""
ALPHA = 0.01
"""Tail probability of the VaR and ES returned with the forecast."""
INSTRUCTIONS = """
Forecast target: VARIANCE. The column y holds returns, and every model
forecasts their conditional variance. This overrides the system prompt:
- Only these models are available: {models}.
- The baseline is EWMA (not SeasonalNaive) and the metric is QLIKE (lower is
  better), not MASE.
- is_better_than_seasonal_naive means: the selected model beats EWMA in QLIKE.
- Start with variance_diagnostics_tool instead of tsfeatures_tool.
- cross_validation_tool always compares every model that is not optional.
  Optional models (ML, neural, foundation; slower, skipped past the time
  budget): {optional}. Name some of them only to add them to the comparison.
- cross_validation_tool compares one-day-ahead forecasts over the selection
  period (the days just before the backtest period) and returns
  Diebold-Mariano p-values and the Model Confidence Set.
- Select the model with the lowest QLIKE.
- detect_anomalies_tool runs a VaR backtest of the selected model
  (one-day-ahead forecasts over the backtest period, the last days, not
  used by the comparison). Call it with level={level}.
- tsfeatures_analysis, model_comparison, risk_analysis and anomaly_analysis
  are replaced by factual text computed from the numbers: do not interpret,
  a short placeholder is enough there.
- reason_for_selection is also replaced by factual text: a placeholder is
  enough there.
- model_details and forecast_analysis: one short factual sentence each. No
  speculation about causes or market regimes.
- Quote only numbers returned by the tools; the number of days of each
  period is given in their output.
- Do not state test results in words (significant, stationary, rejected,
  outperforms...): the report gives every test result from its p-value.
""".replace("{level}", f"{100 * (1 - ALPHA):g}")
"""What the LLM is told on top of the system prompt ({models}: the variance
models available; {optional}: the optional ones among them)."""
QUERY_NOTE = (
    "\nTarget: VARIANCE. eval_df holds QLIKE (lower is better), "
    "not MASE; the baseline is EWMA. Quote only numbers present "
    "in these tables."
)
"""Added to the tables given to the question agent."""
TEST_DAYS = 250
"""One-day-ahead forecasts used to compare and backtest the models."""
TIME_BUDGET = 7 * 60
"""Default seconds allowed on top of the models that are not optional, which
always run in full. The optional models get the first half: the VaR backtest
of the model selected repeats the same number of one-day-ahead forecasts, so
it fits in the second half."""


def _periods(df: pd.DataFrame, test_days: int = TEST_DAYS) -> tuple[int, int]:
    """(selection days, backtest days) per series.

    The VaR backtest uses the last n_bt days. The models are compared on the
    n_sel days just before, so the backtest judges a choice made without its
    days. Each period keeps at least `test_days` days (TEST_DAYS by default)
    of estimation before it.
    A series too short for two periods (under 550 days) gets n_sel = 0: the
    comparison then uses the backtest days too, and the texts say so.
    """
    shortest = int(df.groupby("unique_id").size().min())
    n_bt = min(test_days, shortest - test_days)
    n_sel = min(test_days, shortest - n_bt - test_days)
    return (n_sel if n_sel >= 50 else 0), n_bt


def _test_days(dataset) -> int:
    """The test days of a run (EvalConfig.test_days, TEST_DAYS by default)."""
    return int(getattr(dataset, "test_days", TEST_DAYS))


def _drop_last(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Each series without its last n rows."""
    return df[df.groupby("unique_id").cumcount(ascending=False) >= n]


def history(dataset) -> pd.DataFrame:
    """The returns before every evaluation day (selection and backtest): the
    diagnostics use only this part."""
    n_sel, n_bt = _periods(dataset.df, _test_days(dataset))
    return _drop_last(dataset.df, n_sel + n_bt) if n_bt >= 50 else dataset.df


def check_input(df: pd.DataFrame) -> str:
    """Warning text naming the series that look like prices, or ""."""
    ids = [
        str(uid)
        for uid, series in df.groupby("unique_id")
        if looks_like_prices(series["y"])
    ]
    if not ids:
        return ""
    return (
        f"Series {', '.join(ids)} look like prices, not returns. The variance "
        "models expect returns, e.g. 100 * diff(log(price)). Tell the user."
    )


def diagnose(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """ARCH-LM, Ljung-Box, ADF, KPSS and Jarque-Bera p-values per series."""
    lines, rows = [], {}
    for uid, series in df.groupby("unique_id"):
        pvalues = variance_diagnostics(series["y"])
        # named as p-values, so that the report and the question agent do not
        # read them as test statistics
        rows[uid] = {f"{k}_pvalue": v for k, v in pvalues.items()}
        tests = ", ".join(f"{k} p={v:.3g} ({verdict(v)})" for k, v in pvalues.items())
        lines.append(f"{uid}: {tests}")
    features_df = pd.DataFrame.from_dict(rows, orient="index")
    text = (
        "Null hypotheses: arch_lm no ARCH effect; ljungbox_y and "
        "ljungbox_y2 no autocorrelation of y and y**2; adf unit root; "
        "kpss stationarity; jarque_bera normality.\n" + "\n".join(lines)
    )
    return features_df.rename_axis("unique_id"), text


def score(forecast_df, train_df, models, seasonality=None) -> pd.DataFrame:
    """QLIKE of each model, per series (and cutoff)."""
    check_no_nan(forecast_df, models)
    return evaluate(df=forecast_df, train_df=train_df, metrics=[qlike], models=models)


def _one_step_all(model, ys: list[np.ndarray], n_test: int) -> list:
    """`one_step_variance` of one model for each series."""
    return [model.one_step_variance(y, n_test) for y in ys]


def _one_step_until(model, ys: list[np.ndarray], n_test: int, deadline):
    """_one_step_all, or None if it cannot end by `deadline` (a
    time.perf_counter() value; None: no limit).

    The models that are not `optional` run in this process, with no limit.
    An optional model runs in a spawned process (so that a GPU already used
    here works there too), stopped at the deadline.
    """
    if not getattr(model, "optional", False) or deadline in (None, float("inf")):
        return _one_step_all(model, ys, n_test)
    left = deadline - time.perf_counter()
    if left <= 0:
        return None
    pool = multiprocessing.get_context("spawn").Pool(1)
    try:
        return pool.apply_async(_one_step_all, (model, ys, n_test)).get(left)
    except multiprocessing.TimeoutError:
        return None
    finally:
        pool.terminate()


def one_step_cv(
    df, models, n_test: int, time_budget: float | None = None
) -> tuple[pd.DataFrame, list[str], float | None, dict[str, float]]:
    """unique_id, ds, cutoff, y and one column per model, for the last n_test days.

    The models that are not `optional` run first, all of them. Then the
    budget starts: the optional ones run, in the order given, during the
    first half of `time_budget` seconds (see _one_step_until); those stopped
    or not started are skipped. None: no limit.

    Returns:
        The forecasts, the aliases of the skipped models, the deadline
        (time.perf_counter() value) at the end of the budget, None if no
        limit, and the share of days in fallback of each model run (days
        whose estimation failed and whose forecast is the sample variance of
        the window, over every series).
    """
    series = [s for _, s in df.groupby("unique_id", sort=False)]
    frames = []
    for s in series:
        out = s.iloc[-n_test:][["unique_id", "ds"]].copy()
        out["cutoff"] = s["ds"].iloc[-n_test - 1 : -1].to_numpy()
        out["y"] = s["y"].to_numpy(dtype=float)[-n_test:]
        frames.append(out)
    ordered = sorted(models, key=lambda m: getattr(m, "optional", False))
    ys = [s["y"].to_numpy(dtype=float) for s in series]
    skipped: list[str] = []
    deadline, half = None, None
    fallback: dict[str, float] = {}
    for model in ordered:
        optional = getattr(model, "optional", False)
        if optional and deadline is None and time_budget is not None:
            # the budget starts once every required model has run
            now = time.perf_counter()
            deadline, half = now + time_budget, now + time_budget / 2
        results = _one_step_until(model, ys, n_test, half)
        if results is None:
            skipped.append(model.alias)
            continue
        failed = days = 0
        for out, (variance, fits) in zip(frames, results, strict=True):
            out[model.alias] = variance
            failed += sum(getattr(fit, "fallback", False) for fit in fits)
            days += len(fits)
        fallback[model.alias] = failed / days if days else 0.0
    if deadline is None and time_budget is not None:
        deadline = time.perf_counter() + time_budget
    return pd.concat(frames, ignore_index=True), skipped, deadline, fallback


MAX_FALLBACK_SHARE = 0.05
"""A model whose estimation failed on more than this share of the days of
the comparison (forecast replaced by the sample variance of the window) is
not ranked: its score would be that of the sample variance, under its name."""
SHORT_MIN_TRAIN = 100
"""Short series: fewest returns before the first window of the comparison."""
SHORT_MAX_WINDOWS = 20


def _short_windows(df: pd.DataFrame, h: int) -> int:
    """Windows of h days of the comparison of a short series: as many as the
    shortest series allows after SHORT_MIN_TRAIN returns (half the series at
    least), at most SHORT_MAX_WINDOWS."""
    shortest = int(df.groupby("unique_id").size().min())
    train = max(SHORT_MIN_TRAIN, shortest // 2)
    return int(max(1, min(SHORT_MAX_WINDOWS, (shortest - train) // h)))


def _fallback_text(fallback: dict[str, float], excluded: list[str]) -> str:
    """The days in fallback of each model that had some, and the models left
    out of the ranking."""
    shares = {m: s for m, s in fallback.items() if s > 0}
    if not shares:
        return "Days in fallback (estimation failed): none."
    parts = ", ".join(f"{m} {100 * s:.1f}%" for m, s in sorted(shares.items()))
    text = (
        "Days in fallback (estimation failed, forecast replaced by the sample "
        f"variance of the window): {parts}."
    )
    if excluded:
        text += (
            f" Not ranked (more than {100 * MAX_FALLBACK_SHARE:g}% of days in "
            f"fallback): {', '.join(excluded)}."
        )
    return text


def compare(dataset, models) -> tuple[pd.DataFrame, pd.DataFrame | None, str]:
    """QLIKE of one-day-ahead forecasts over the backtest period, with
    Diebold-Mariano and MCS. Short series (< 300 days): cross-validation on
    several windows of h days (see _short_windows). `dataset.time_budget`:
    seconds on top of the required models (see TIME_BUDGET); sets
    `dataset.deadline` for the VaR backtest.

    A model with more than MAX_FALLBACK_SHARE of its days in fallback is
    left out of the ranking (the baseline is always kept).

    Returns:
        eval_df, the forecasts compared (one-day-ahead, or the windows of a
        short series) and the text of the tests.
    """
    n_sel, n_bt = _periods(dataset.df, _test_days(dataset))
    budget = getattr(dataset, "time_budget", None)
    skipped: list[str] = []
    fallback: dict[str, float] = {}
    if n_bt < 50:
        return _compare_short(dataset, models)
    if n_sel:
        cv, skipped, dataset.deadline, fallback = one_step_cv(
            _drop_last(dataset.df, n_bt), models, n_sel, budget
        )
    else:
        cv, skipped, dataset.deadline, fallback = one_step_cv(
            dataset.df, models, n_bt, budget
        )
    threshold = getattr(dataset, "max_fallback_share", MAX_FALLBACK_SHARE)
    excluded = [
        m.alias
        for m in models
        if fallback.get(m.alias, 0.0) > threshold and m.alias != BASELINE
    ]
    aliases = [
        m.alias for m in models if m.alias not in skipped and m.alias not in excluded
    ]
    cv = cv.drop(columns=excluded)
    eval_df = score(cv, dataset.df, aliases)
    eval_df = eval_df.groupby(["metric"], as_index=False).mean(numeric_only=True)
    note = (
        f"QLIKE of {n_sel or n_bt} one-day-ahead forecasts per series. "
        + _period_text(n_sel, n_bt)
        + "\n"
        + _fallback_text(fallback, excluded)
        + "\n"
        + dm_summary(cv, eval_df, aliases, baseline=BASELINE)
        + "\n"
        + mcs_summary(cv, aliases)
        + "\n"
        + error_text(cv, aliases)
    )
    if skipped:
        note += (
            "\nNot compared (time budget of the analysis reached): "
            f"{', '.join(skipped)}."
        )
    return eval_df, cv, note


def _compare_short(dataset, models) -> tuple[pd.DataFrame, pd.DataFrame | None, str]:
    """Comparison of a series too short for the one-day-ahead protocol (under
    TEST_DAYS + 50 days): cross-validation on several windows of h days,
    QLIKE, and the Diebold-Mariano and MCS tests when there are 2 windows or
    more. The text says that the protocol changed."""
    n_windows = _short_windows(dataset.df, dataset.h)
    cv = TimeCopilotForecaster(models=models).cross_validation(
        df=dataset.df,
        h=dataset.h,
        freq=dataset.freq,
        n_windows=n_windows,
        step_size=dataset.h,
    )
    aliases = [m.alias for m in models if m.alias in cv.columns]
    eval_df = score(cv, dataset.df, aliases)
    eval_df = eval_df.groupby(["metric"], as_index=False).mean(numeric_only=True)
    shortest = int(dataset.df.groupby("unique_id").size().min())
    note = (
        f"Series too short for the one-day-ahead protocol ({shortest} returns, "
        f"{_test_days(dataset) + 50} needed): QLIKE over {n_windows} window(s) of "
        f"{dataset.h} days, each model re-estimated before each window. No "
        "separate days are kept for the VaR backtest."
    )
    if n_windows >= 2:
        note += (
            "\n"
            + dm_summary(cv, eval_df, aliases, baseline=BASELINE, h=dataset.h)
            + "\n"
            + mcs_summary(cv, aliases)
        )
    else:
        note += " One window only: no Diebold-Mariano nor MCS test."
    return eval_df, cv, note


ERRORS_HEAD = (
    "One-day-ahead variance forecasts of every model against the realized "
    "returns (null hypotheses: the mean of r^2/variance is 1, with Newey-West "
    "standard errors; no autocorrelation of r^2/variance):"
)


def error_text(cv: pd.DataFrame, models: list[str]) -> str:
    """Calibration tests of every model on the one-day-ahead
    forecasts (measures.variance_error_tests), as a table in text."""
    table = error_table(cv, models, variance_error_tests)
    return ERRORS_HEAD + "\n" + table.to_string(index=False, float_format="%.3g")


def _period_text(n_sel: int, n_bt: int) -> str:
    if n_sel:
        return (
            f"Compared on the {n_sel} days before the last {n_bt}, which are kept "
            "for the VaR backtest."
        )
    return (
        "The series is too short to keep separate days for the VaR backtest: it "
        "uses the same days, so its p-values are optimistic."
    )


WINNER_CURSE = (
    "The lowest score among several models on the same days is optimistic "
    "(the best of several noisy scores); the MCS lists the models that cannot "
    "be told apart, and the VaR backtest gives a score measured after the choice."
)


def _after_choice(bt: pd.DataFrame, alias: str, cv_df) -> str:
    """QLIKE of the backtest forecasts, and whether its days were used to choose."""
    value = float(qlike_pointwise(bt["y"], bt[alias]).mean())
    shared = cv_df is not None and bool(set(bt["ds"]) & set(cv_df["ds"]))
    where = (
        "same days as the model comparison: optimistic"
        if shared
        else "days not used to choose the model"
    )
    return f"QLIKE of {alias} over the backtest: {value:.4f} ({where})."


def forecast(dataset, model) -> tuple[pd.DataFrame, dict, str]:
    """Variance forecast with sigma, VaR and ES at 99%, and the fits.

    Returns:
        fcst_df, the VolatilityFit per series, and the fitted parameters text.
    """
    fcst_df = TimeCopilotForecaster(models=[model]).forecast(
        df=dataset.df, h=dataset.h, freq=dataset.freq
    )
    fits = dict(model.fits_)
    fcst_df = add_risk_columns(fcst_df, model.alias, fits, alpha=ALPHA)
    return fcst_df, fits, describe_fits(fits)


def var_backtest(
    df, model, n_test: int = TEST_DAYS, alpha: float = ALPHA, deadline=None
):
    """One-day-ahead VaR over the last n_test days, and the exceedances; None
    if the model cannot end by `deadline` (see _one_step_until).

    Same forecasts as the model comparison (rolling re-estimation); each day's
    VaR and ES use the innovation law estimated for that day.
    """
    alias, pct = model.alias, round(100 * (1 - alpha))
    series = [s for _, s in df.groupby("unique_id", sort=False)]
    ys = [s["y"].to_numpy(dtype=float) for s in series]
    results = _one_step_until(model, ys, n_test, deadline)
    if results is None:
        return None
    frames = []
    for s, (variance, fits) in zip(series, results, strict=True):
        out = s.iloc[-n_test:][["unique_id", "ds", "y"]].copy()
        q, es = np.array([tail_factors(fit, alpha) for fit in fits]).T
        mean = np.array([mean_path(fit, 1)[0] for fit in fits])
        sigma = np.sqrt(variance)
        out[alias] = variance
        out[f"{alias}-mean"] = mean
        out[f"{alias}-sigma"] = sigma
        out[f"{alias}-VaR-{pct}"] = -(mean + q * sigma)
        out[f"{alias}-ES-{pct}"] = -(mean + es * sigma)
        frames.append(out)
    bt = pd.concat(frames, ignore_index=True)
    bt[f"{alias}-anomaly"] = bt["y"] < -bt[f"{alias}-VaR-{pct}"]
    return bt


def detect(dataset, model, level: int) -> tuple[pd.DataFrame | None, str]:
    """VaR backtest of the model over the backtest period, at the level of
    the VaR it forecasts (1 - ALPHA): the `level` asked by the caller (the
    LLM's tool argument) is not used, so that the backtest always checks the
    VaR given in the forecast, whatever the LLM passes."""
    n_sel, n_bt = _periods(dataset.df, _test_days(dataset))
    if n_bt < 50:
        return None, "Series too short for a VaR backtest (need 300 days)."
    alpha = ALPHA
    bt = var_backtest(
        dataset.df, model, n_bt, alpha, getattr(dataset, "deadline", None)
    )
    if bt is None:
        return None, (
            f"VaR backtest of {model.alias} not run: time budget of the "
            "analysis reached."
        )
    text = backtest_summary(bt, model.alias, alpha)
    return bt, text + "\n" + _period_text(n_sel, n_bt)


def factual_text(result) -> dict[str, str]:
    """Report fields rewritten from the numbers only (no LLM text)."""
    features = "No time series features computed."
    if result.features_df is not None and not result.features_df.empty:
        features = "\n".join(
            f"{uid}: " + ", ".join(f"{k}={v:.4g}" for k, v in row.items())
            for uid, row in result.features_df.iterrows()
        )
    comparison = "No cross-validation."
    reason = "No model comparison."
    model = result.output.selected_model
    if result.eval_df is not None:
        scores = result.eval_df.drop(columns="metric").iloc[0].sort_values()
        values = ", ".join(f"{m}={v:.4f}" for m, v in scores.items())
        comparison = f"{METRIC} (lower is better): {values}. Lowest: {scores.index[0]}."
        cv_df = getattr(result, "cv_df", None)
        note = getattr(result, "compare_note", None)
        if note:
            # the text of the comparison as run: periods, days in fallback,
            # models not ranked, Diebold-Mariano, MCS, calibration
            comparison = (
                f"{METRIC} (lower is better): {values}. Lowest: {scores.index[0]}.\n"
                + note
            )
        elif cv_df is not None:
            models = list(scores.index)
            n = len(cv_df) // cv_df["unique_id"].nunique()
            comparison = (
                f"{METRIC} of {n} one-day-ahead forecasts per series (lower is "
                f"better): {values}. Lowest: {scores.index[0]}.\n"
                + dm_summary(cv_df, result.eval_df, models, baseline=BASELINE)
                + "\n"
                + mcs_summary(cv_df, models)
                + "\n"
                + error_text(cv_df, models)
            )
        reason = (
            f"{model} has a {METRIC} of {scores[model]:.4f}, against "
            f"{scores[BASELINE]:.4f} for the {BASELINE} baseline; lowest: "
            f"{scores.idxmin()} ({scores.min():.4f}). Diebold-Mariano and MCS "
            "results are in the model comparison above. " + WINNER_CURSE
        )
    risk = "No forecast."
    fcst, fits = result.fcst_df, getattr(result, "fits", None)
    if fcst is not None and fits is not None:
        var_col = next(c for c in fcst.columns if c.startswith(f"{model}-VaR-"))
        es_col = next(c for c in fcst.columns if c.startswith(f"{model}-ES-"))
        lines = [describe_fits(fits)]
        for uid, g in fcst.groupby("unique_id", sort=False):
            for _, row in g.iloc[[0, -1]].iterrows():
                lines.append(
                    f"{uid} {row['ds']:%Y-%m-%d}: sigma={row[f'{model}-sigma']:.4f}, "
                    f"{var_col}={row[var_col]:.4f}, {es_col}={row[es_col]:.4f}"
                )
        risk = "\n".join(lines)
    anomalies = "No VaR backtest."
    bt = getattr(result, "anomalies_df", None)
    if bt is not None:
        hit_col = next(c for c in bt.columns if c.endswith("-anomaly"))
        bt_model = hit_col.removesuffix("-anomaly")
        var_col = next(c for c in bt.columns if c.startswith(f"{bt_model}-VaR-"))
        alpha = 1 - int(var_col.rsplit("-", 1)[1]) / 100
        anomalies = (
            backtest_summary(bt, bt_model, alpha)
            + "\n"
            + _after_choice(bt, bt_model, getattr(result, "cv_df", None))
        )
    return {
        "tsfeatures_analysis": features,
        "model_comparison": comparison,
        "reason_for_selection": reason,
        "risk_analysis": risk,
        "anomaly_analysis": anomalies,
    }


def preprocessing(dataset, model) -> str:
    """The returns are never preprocessed: no date or value is added or
    filled (an interpolated return would lower the variance)."""
    return "None: the returns are used as given (no date or value added or filled)."


def report(result) -> str:
    """Markdown report of a variance analysis: numbers, plus one short reason."""
    out = result.output
    lines = [f"# Volatility report: {out.selected_model}", ""]
    lines += ["## Data and diagnostics", out.tsfeatures_analysis, ""]
    if getattr(result, "preprocessing_note", None):
        lines += ["## Preprocessing", result.preprocessing_note, ""]
    lines += [f"## Model comparison ({METRIC}, lower is better)"]
    if result.eval_df is not None:
        lines += ["```", result.eval_df.to_string(index=False), "```"]
    lines += [out.model_comparison, ""]
    lines += ["## Selected model", out.reason_for_selection, ""]
    lines += ["## Forecast and risk"]
    if result.fcst_df is not None:
        lines += ["```", result.fcst_df.to_string(index=False), "```"]
    lines += [out.risk_analysis or "", ""]
    lines += ["## VaR backtest", out.anomaly_analysis, ""]
    config = getattr(result, "config", None)
    days = config.test_days if config is not None else TEST_DAYS
    lines += [
        "## Limits",
        "Returns are assumed to have zero mean. The VaR is parametric, from the "
        "fitted innovation law. In the model comparison and the backtest, each "
        f"model is re-estimated every day on a rolling window (the returns before "
        f"the last {days} days, moved one day at a time); AutoGARCH chooses "
        "its specification once, on the first window. The models are compared "
        f"on the {days} days before the backtest period, so the backtest days are "
        "not used to choose (unless the series is too short, as then said). "
        "Diagnostics use only the returns before these days. Models on log(r**2) "
        "(names ending in Vol) estimate no innovation law: their VaR uses the "
        "normal law.",
    ]
    return "\n".join(lines)


def plot_models(df, fcst_df, models, anomalies_df=None):
    """plot() for the first of `models`, with its VaR backtest if any."""
    return plot(df, fcst_df, models[0], anomalies_df)


def plot(df, fcst_df, model, backtest_df=None, unique_id=None, last=TEST_DAYS):
    """Returns as grey bars, the +/-2 sigma forecast band and the backtest VaR."""
    import matplotlib.pyplot as plt

    uid = unique_id if unique_id is not None else df["unique_id"].iloc[0]
    hist = df[df["unique_id"] == uid].tail(last)
    fc = fcst_df[fcst_df["unique_id"] == uid]
    sigma = np.sqrt(fc[model])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(hist["ds"], hist["y"], color="0.75", width=1.0, label="returns")
    ax.fill_between(fc["ds"], -2 * sigma, 2 * sigma, color="C3", alpha=0.2)
    ax.plot(fc["ds"], 2 * sigma, color="C3", label="forecast ±2σ")
    ax.plot(fc["ds"], -2 * sigma, color="C3")
    if backtest_df is not None:
        bt = backtest_df[backtest_df["unique_id"] == uid]
        var_col = next(c for c in bt.columns if c.startswith(f"{model}-VaR-"))
        ax.plot(bt["ds"], -bt[var_col], color="k", lw=0.8, label=f"backtest {var_col}")
        hits = bt[bt[f"{model}-anomaly"]]
        ax.scatter(hits["ds"], hits["y"], color="C3", zorder=3, label="exceedances")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"{uid}: {model} volatility")
    ax.legend(loc="upper left")
    return fig


def estimate(
    df: pd.DataFrame, h: int, freq: str, models, design: Design | None = None
) -> tuple:
    """Estimation of the variance models on all the returns (no forecast
    evaluation). Only the models that are always compared (not `optional`)
    are estimated: the optional ones (machine learning, neural, foundation)
    give no standard errors. The variance models take no regressors: the
    exogenous columns are left out, and a note says so."""
    keys = ["unique_id", "ds", "y"]
    extra = [c for c in df.columns if c not in keys]
    table, notes, residuals = estimation.estimate_models(
        df[keys], h, freq, [m for m in models if not m.optional], design
    )
    if extra:
        notes.append(
            "Exogenous columns not used (the variance models take no "
            f"regressors): {', '.join(extra)}."
        )
    return table, notes, residuals


NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
"""A number written in a text."""


QUANTITY_WORDS = {
    "variance": re.compile(r"\bvariances?\b", re.IGNORECASE),
    "sigma": re.compile(
        r"\b(volatility|volatilities|sigma|standard deviation)\b", re.IGNORECASE
    ),
    "VaR": re.compile(r"\bVaR\b|\bvalue[- ]at[- ]risk\b", re.IGNORECASE),
    "ES": re.compile(r"\bES\b|\bexpected shortfall\b"),
}
"""The words that name each quantity of a variance forecast."""


def _quantity(column: str, models) -> str | None:
    """The quantity in a column of a variance forecast: "{model}" is the
    variance, "{model}-sigma" the volatility, "{model}-VaR-99" and
    "{model}-ES-99" the risk measures (None: another column)."""
    for model in models:
        if column == model:
            return "variance"
        rest = column.removeprefix(f"{model}-")
        if rest != column:
            kind = rest.split("-")[0]
            return kind if kind in QUANTITY_WORDS else None
    return None


def mislabelled(text: str, fcst_df) -> list[str]:
    """Sentences that put a number of the forecast under the name of another
    quantity, e.g. a variance called a volatility: the sentence names one or
    more quantities, the number is a value of the forecast, and none of the
    columns that hold this value is of a quantity the sentence names (the
    variance forecast holds several quantities)."""
    if fcst_df is None:
        return []
    models = [
        c
        for c in fcst_df.columns
        if c not in ("unique_id", "ds") and f"{c}-sigma" in fcst_df.columns
    ]
    values = [
        (kind, float(v))
        for c in fcst_df.columns
        if (kind := _quantity(c, models))
        for v in fcst_df[c].dropna()
    ]
    bad = []
    for line in text.split("\n"):
        for sentence in re.split(r"(?<=\.)[ \t]+", line):
            named = {k for k, w in QUANTITY_WORDS.items() if w.search(sentence)}
            if not named:
                continue
            for token in NUMBER.findall(sentence):
                digits = len(token.split(".")[1]) if "." in token else 0
                if digits == 0:
                    continue  # a level (99), a count, a horizon
                kinds = {
                    kind
                    for kind, v in values
                    if abs(round(v, digits) - float(token)) < 0.5 * 10**-digits
                }
                if kinds and not kinds & named:
                    bad.append(sentence)
                    break
    return bad
