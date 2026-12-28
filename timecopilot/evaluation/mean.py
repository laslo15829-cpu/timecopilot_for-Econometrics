"""Evaluation of the mean target: MASE over rolling cross-validation windows
against SeasonalNaive, Diebold-Mariano and MCS, anomalies from out-of-sample
errors."""

import time
from functools import partial

import numpy as np
import pandas as pd
from scipy import stats
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mase

from ..forecaster import TimeCopilotForecaster
from ..models.utils.design import Design
from ..models.utils.forecaster import Forecaster
from ..models.utils.preprocessing import Interpolated, fill_missing
from . import estimation
from .measures import (
    check_no_nan,
    dm_summary,
    error_table,
    error_tests,
    granger_pairs,
    granger_summary,
    integration_order,
    johansen_ranks,
    mcs_summary,
    per_metric,
    structural_breaks,
    unit_root_pvalues,
    verdict,
    vif,
)
from .process import call_until

BASELINE = "SeasonalNaive"
METRIC = "MASE"
N_WINDOWS = 5
"""Rolling cross-validation windows of h periods each. The first ones compare
the models; the last one scores the chosen model on periods not used to
choose it."""
TIME_BUDGET = 7 * 60
"""Default seconds allowed to the optional models (machine learning, neural,
foundation) on top of the models always compared, which run in full."""
INSTRUCTIONS = """
- cross_validation_tool always compares every model that is not optional
  (statistical and econometric models), with the baseline. Optional models
  (ML, neural, foundation, ensembles): {optional}. Name those that the user
  asks for, else two or three that suit the length and the features of the
  series. They run one after the other, in the order given, within a time
  budget: the most promising first.
- model_details and forecast_analysis: quote only numbers returned by the
  tools, and do not state test results in words (significant, stationary,
  rejected, outperforms...): the report gives every test result from its
  p-value.
"""
"""What the LLM is told on top of the system prompt ({models}: the mean
models available; {optional}: the optional ones among them)."""
QUERY_NOTE = ""
"""Added to the tables given to the question agent ("" : nothing)."""


def check_input(df: pd.DataFrame) -> str:
    """No check for the mean target."""
    return ""


def n_windows(dataset) -> int:
    """N_WINDOWS, or fewer when the shortest series cannot hold them and still
    keep two seasons (and at least h periods) for the first estimation."""
    shortest = int(dataset.df.groupby("unique_id").size().min())
    first_fit = max(2 * dataset.seasonality, dataset.h)
    wanted = getattr(dataset, "n_windows", N_WINDOWS)
    return int(np.clip((shortest - first_fit) // dataset.h, 1, wanted))


def history(dataset) -> pd.DataFrame:
    """The series before the first cross-validation window: the features,
    the diagnostics and the choice of specification of the Auto models use
    only this part."""
    df = dataset.df
    n = n_windows(dataset) * dataset.h
    first = df[df.groupby("unique_id").cumcount(ascending=False) >= n]
    # missing values filled from the history itself (it ends before the first
    # window): the features, the tests and the choice of specification
    return fill_missing(first) if first["y"].isna().any() else first


LJUNG_BOX_LAGS = 10
"""Ljung-Box lags for a non-seasonal series (Hyndman and Athanasopoulos,
Forecasting: Principles and Practice, section 5.4)."""


def ljung_box_lags(seasonality: int, n: int) -> int:
    """The textbook rule: 2m lags for a seasonal series of period m, else
    LJUNG_BOX_LAGS, and at most n / 5."""
    lags = 2 * seasonality if seasonality > 1 else LJUNG_BOX_LAGS
    return max(1, min(lags, n // 5))


def diagnostics(train: pd.DataFrame, seasonality: int) -> str:
    """ADF, KPSS and Ljung-Box p-values of each series (before any window)."""
    from arch.unitroot import ADF, KPSS
    from statsmodels.stats.diagnostic import acorr_ljungbox

    lines = [
        "Null hypotheses: adf unit root; kpss stationarity; "
        "ljungbox no autocorrelation up to the lag shown (on the differences "
        "when the ADF test does not reject a unit root: in levels, a trending "
        "series always rejects it)."
    ]
    for uid, s in train.groupby("unique_id", sort=False):
        y = s["y"].to_numpy(dtype=float)
        d = integration_order(y)
        z = np.diff(y, n=d) if d else y
        lags = ljung_box_lags(seasonality, len(z))
        lb = float(acorr_ljungbox(z, lags=[lags])["lb_pvalue"].iloc[0])
        on = f", differences of order {d}" if d else ""
        p_adf, p_kpss = float(ADF(y).pvalue), float(KPSS(y).pvalue)
        lines.append(
            f"{uid}: adf p={p_adf:.3g} ({verdict(p_adf)}), "
            f"kpss p={p_kpss:.3g} ({verdict(p_kpss)}), "
            f"ljungbox (lag {lags}{on}) p={lb:.3g} ({verdict(lb)})"
        )
    return "\n".join(lines)


def score(forecast_df, train_df, models, seasonality) -> pd.DataFrame:
    """MASE of each model, per series and cutoff."""
    check_no_nan(forecast_df, models)
    metric = partial(mase, seasonality=seasonality)
    return evaluate(df=forecast_df, train_df=train_df, metrics=[metric], models=models)


WINNER_CURSE = (
    "The lowest score among several models on the same windows is optimistic "
    "(the best of several noisy scores): the MCS lists the models that cannot "
    "be told apart, and the last window gives a score measured after the choice."
)


def uses_exog(dataset, model) -> bool:
    """Whether the model gets the exogenous columns of the dataset."""
    return dataset.exog_df is not None and model.supports_native_futr_exog()


def with_exog(dataset) -> pd.DataFrame:
    """The series with its exogenous columns (the series alone without)."""
    if dataset.exog_df is None:
        return dataset.df
    return dataset.df.merge(dataset.exog_df, on=["unique_id", "ds"], how="left")


def exog_text(dataset, models) -> str:
    """Which models use the exogenous columns ("" without any)."""
    if dataset.exog_df is None:
        return ""
    used = [m.alias for m in models if uses_exog(dataset, m)]
    alone = [m.alias for m in models if not uses_exog(dataset, m)]
    return (
        f"{dataset.exog_note} Used by: {', '.join(used) or 'none'}; "
        f"compared on y alone: {', '.join(alone) or 'none'}."
    )


def joint(dataset) -> bool:
    """Whether the panel can be modelled jointly: at least two series,
    observed on the same dates."""
    dates = dataset.df.groupby("unique_id")["ds"].apply(tuple)
    return len(dates) > 1 and dates.nunique() == 1


def ready(dataset, model):
    """The model as it runs on the dataset: wrapped by Interpolated when y
    has missing values (each fit fills them from its own data)."""
    if (
        dataset.df["y"].isna().any()
        and not model.multivariate
        and not isinstance(model, Interpolated)
    ):
        return Interpolated(model)
    return model


def usable(dataset, models) -> tuple[list, str]:
    """The models that can run on the dataset, and a note on those left out
    (the estimators that do not forecast; the models of positive values on a
    series with zeros or negative values; the seasonal adjustment on a series
    without season; the multivariate models without a joint panel)."""
    notes = []
    estimators = [m.alias for m in models if not m.forecasts]
    if estimators:
        notes.append(
            f"Left out: {', '.join(estimators)} (estimators that do not "
            "forecast: see TimeCopilot.estimate)."
        )
    kept = [m for m in models if m.forecasts]
    if (dataset.df["y"] <= 0).any():
        out = [m.alias for m in kept if m.requires_positive]
        kept = [m for m in kept if not m.requires_positive]
        if out:
            notes.append(
                f"Left out: {', '.join(out)} (defined on positive values only; "
                "y has zeros or negative values)."
            )
    if dataset.seasonality < 2:
        out = [m.alias for m in kept if m.seasonal_only]
        kept = [m for m in kept if not m.seasonal_only]
        if out:
            notes.append(
                f"Left out: {', '.join(out)} (they need a seasonal series; the "
                "season length is 1)."
            )
    if dataset.df["y"].isna().any():
        out = [m.alias for m in kept if m.multivariate]
        kept = [ready(dataset, m) for m in kept if not m.multivariate]
        notes.append(
            f"y has {int(dataset.df['y'].isna().sum())} missing value(s): each "
            "fit fills them from its own data (linear interpolation in time, "
            "the last value carried forward at the end); the periods with a "
            "missing value are not scored."
            + (f" Left out: {', '.join(out)} (multivariate)." if out else "")
        )
    if not joint(dataset):
        out = [m.alias for m in kept if m.multivariate]
        kept = [m for m in kept if not m.multivariate]
        if out:
            notes.append(
                f"Left out: {', '.join(out)} (multivariate models need at least "
                "two series observed on the same dates)."
            )
    return kept, " ".join(notes)


def _joint_cross_validation(dataset, models, df, kwargs) -> pd.DataFrame:
    """Cross-validation of the multivariate models: the specification is
    chosen once on the history of all the series side by side, then only the
    coefficients are re-estimated in each window."""
    first = history(dataset).merge(
        df.drop(columns="y"), on=["unique_id", "ds"], how="left"
    )
    Y, X = models[0].joint_history(first)
    fixed = [m.fixed_specification(Y, dataset.freq, X) for m in models]
    return TimeCopilotForecaster(models=fixed).cross_validation(df=df, **kwargs)


def _cross_validation(dataset, models, n: int) -> pd.DataFrame:
    """Rolling cross-validation of n windows. An Auto model chooses its
    specification once per series, on the history before the first window,
    and keeps it in every window (only the coefficients are re-estimated).
    The models that take exogenous regressors get the exogenous columns."""
    kwargs = {"h": dataset.h, "freq": dataset.freq, "n_windows": n}
    full = with_exog(dataset)
    exog_cols = [c for c in full.columns if c not in ("unique_id", "ds", "y")]
    keys = ["unique_id", "ds", "cutoff", "y"]
    parts = []
    multi = [m for m in models if m.multivariate]
    if multi:
        df = full if dataset.exog_df is not None else dataset.df
        parts.append(
            _joint_cross_validation(dataset, multi, df, kwargs).set_index(keys)
        )
    for exog in (False, True):
        group = [
            m for m in models if uses_exog(dataset, m) == exog and not m.multivariate
        ]
        df = full if exog else dataset.df
        plain = [m for m in group if not m.selects_specification]
        auto = [m for m in group if m.selects_specification]
        if plain:
            cv = TimeCopilotForecaster(models=plain).cross_validation(df=df, **kwargs)
            parts.append(cv.set_index(keys))
        if not auto:
            continue
        per_series = []
        first = history(dataset).merge(
            full.drop(columns="y"), on=["unique_id", "ds"], how="left"
        )
        for uid, train in first.groupby("unique_id", sort=False):
            y = train["y"].to_numpy(dtype=float)
            X = train[exog_cols].to_numpy(dtype=float) if exog else None
            fixed = [m.fixed_specification(y, dataset.freq, X) for m in auto]
            per_series.append(
                TimeCopilotForecaster(models=fixed).cross_validation(
                    df=df[df["unique_id"] == uid], **kwargs
                )
            )
        parts.append(pd.concat(per_series).set_index(keys))
    return pd.concat(parts, axis=1).reset_index()


def _add_scale(cv: pd.DataFrame, train: pd.DataFrame, seasonality: int):
    """Add the MASE scale of each series: the in-sample MAE of the seasonal
    naive forecast on the history (the part before the first window)."""
    m = seasonality
    scale = train.groupby("unique_id")["y"].apply(
        lambda y: np.mean(np.abs(y.to_numpy()[m:] - y.to_numpy()[:-m]))
    )
    return cv.assign(scale=cv["unique_id"].map(scale).to_numpy())


def _scaled_errors(cv: pd.DataFrame, models) -> pd.DataFrame:
    """Absolute errors divided by the scale: the pointwise losses whose mean
    over a series is its MASE."""
    return pd.DataFrame(
        {m: (np.abs(cv["y"] - cv[m]) / cv["scale"]).to_numpy() for m in models}
    )


def _selection(cv: pd.DataFrame, n: int):
    """The windows that compare the models, and the last one (None when n
    is 1: there is no window left after the choice)."""
    if n == 1:
        return cv, None
    last = cv["cutoff"] == cv["cutoff"].max()
    return cv[~last], cv[last]


def _within_budget(
    dataset, models, n: int, deadline: float | None
) -> tuple[list[pd.DataFrame], list[str], dict[str, str]]:
    """Cross-validation of the optional models, one after the other, each in a
    new process stopped at `deadline` (a time.perf_counter() value; None: no
    limit, in this process). A model that fails (a series too short for it, a
    download refused) does not stop the others.

    Returns:
        The cross-validation of each model that ended in time, the aliases of
        those stopped or not started, and the error of each one that failed.
    """
    parts, skipped, failed = [], [], {}
    for model in models:
        try:
            if deadline is None:
                part = _cross_validation(dataset, [model], n)
            else:
                left = deadline - time.perf_counter()
                part = call_until(left, _cross_validation, dataset, [model], n)
            check_no_nan(part, [model.alias])
            parts.append(part)
        except TimeoutError:
            skipped.append(model.alias)
        except Exception as error:  # noqa: BLE001 - named in the text of the tests
            reason = " ".join(str(error).split())[:200]
            failed[model.alias] = f"{type(error).__name__}: {reason}"
    return parts, skipped, failed


def _cross_validation_all(
    dataset, models, n: int
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """The models that are not optional, in full, then the optional ones
    within the time budget of the run (`dataset.time_budget`, see
    EvalConfig.time_budget_mean); sets `dataset.deadline`, which the anomaly
    detection of an optional model shares. Returns the forecasts, the aliases
    of the optional models stopped by the budget, and the errors of those that
    failed."""
    required = [m for m in models if not m.optional]
    optional = [m for m in models if m.optional]
    cv = _cross_validation(dataset, required, n)
    # the budget starts once every required model has run
    budget = getattr(dataset, "time_budget", None)
    if budget is None or budget == float("inf"):
        dataset.deadline = None
    else:
        dataset.deadline = time.perf_counter() + budget
    parts, skipped, failed = _within_budget(dataset, optional, n, dataset.deadline)
    keys = ["unique_id", "ds", "cutoff"]
    for part in parts:
        cv = cv.merge(part.drop(columns="y"), on=keys, how="left")
    return cv, skipped, failed


def compare(dataset, models) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Rolling cross-validation of the models: MASE averaged over the series
    and the comparison windows, Diebold-Mariano and MCS on the scaled errors,
    and the ADF, KPSS and Ljung-Box tests of the history.

    Returns:
        eval_df (comparison windows only), the cross-validation forecasts of
        every window (the last one scores the chosen model), and the text of
        the tests.
    """
    models, left_out = usable(dataset, models)
    n = n_windows(dataset)
    train = history(dataset)
    cv, skipped, failed = _cross_validation_all(dataset, models, n)
    models = [m for m in models if m.alias not in skipped and m.alias not in failed]
    cv = cv.dropna(subset=["y"])  # unscored
    dataset.cv = cv
    cv = _add_scale(cv, train, dataset.seasonality)
    aliases = [m.alias for m in models]
    sel, _ = _selection(cv, n)
    eval_df = score(sel.drop(columns="scale"), train, aliases, dataset.seasonality)
    eval_df = per_metric(eval_df)
    losses = _scaled_errors(sel, aliases)
    windows = n - 1 if n > 1 else 1
    note = [
        f"MASE over {windows} rolling window(s) of {dataset.h} periods per series."
        + (
            " The last window is kept to score the chosen model."
            if n > 1
            else " The series is too short to keep a window after the choice: "
            "the score of the chosen model is optimistic."
        ),
        exog_text(dataset, models),
        left_out,
        granger_summary(train, dataset.exog_df) if dataset.exog_df is not None else "",
        granger_pairs(train) if any(m.multivariate for m in models) else "",
        dm_summary(sel, eval_df, aliases, BASELINE, dataset.h, losses=losses),
        mcs_summary(sel, aliases, losses=losses),
        error_text(sel, aliases, dataset.h),
        diagnostics(train, dataset.seasonality),
    ]
    if skipped:
        note.append(
            f"Not compared (time budget of the analysis reached): {', '.join(skipped)}."
        )
    if failed:
        errors = "; ".join(f"{m} ({error})" for m, error in failed.items())
        note.append(f"Not compared (failed on these data): {errors}.")
    return eval_df, cv, "\n".join(filter(None, note))


ERRORS_HEAD = (
    "Out-of-sample forecast errors of every model, scaled by the in-sample "
    "MAE of the seasonal naive method so that the series can be pooled "
    "(null hypotheses: unbiased; Mincer-Zarnowitz a=0 and b=1; Newey-West "
    "standard errors over h-1 lags; indicative on few windows, where these "
    "tests reject too often):"
)


def error_text(cv: pd.DataFrame, models: list[str], h: int) -> str:
    """Bias and Mincer-Zarnowitz tests of every model on the comparison
    windows (measures.error_tests), as a table in text."""
    scaled = cv.assign(**{c: cv[c] / cv["scale"] for c in ["y", *models]})
    table = error_table(scaled, models, partial(error_tests, h=h))
    return ERRORS_HEAD + "\n" + table.to_string(index=False, float_format="%.3g")


def after_choice(cv: pd.DataFrame | None, model: str) -> str:
    """MASE of the chosen model and of the baseline on the last window, which
    was not used to choose ("" when there is no such window)."""
    if cv is None or model not in cv.columns or cv["cutoff"].nunique() < 2:
        return ""
    _, last = _selection(cv, cv["cutoff"].nunique())
    pair = list(dict.fromkeys([model, BASELINE]))
    errors = _scaled_errors(last, pair).assign(unique_id=last["unique_id"].to_numpy())
    scores = errors.groupby("unique_id")[pair].mean().mean()
    text = f"{model} on the last window (not used to choose): MASE {scores[model]:.4f}"
    if model != BASELINE:
        text += f", against {scores[BASELINE]:.4f} for {BASELINE}"
    return text + "."


def forecast(dataset, model) -> tuple[pd.DataFrame, None, str]:
    """Point forecast of one model, with the exogenous values over the
    horizon when it takes them. Returns fcst_df, no fits, and the text on
    the exogenous columns."""
    if model.multivariate and not joint(dataset):
        raise ValueError(usable(dataset, [model])[1])
    model = ready(dataset, model)
    exog = uses_exog(dataset, model)
    fcst_df = TimeCopilotForecaster(models=[model]).forecast(
        df=with_exog(dataset) if exog else dataset.df,
        h=dataset.h,
        freq=dataset.freq,
        X_df=dataset.X_df if exog else None,
    )
    inference = model.inference_text()
    return (
        fcst_df,
        None,
        "\n".join(filter(None, [exog_text(dataset, [model]), inference])),
    )


def _series_anomalies(model, series, freq: str, h: int, level: int, first: int):
    """The rolling windows of one series after a first fit of two seasons. A
    model that cannot be estimated on so few values (a model with lags, or a
    state-space model, on an annual series whose season is one year) starts
    after the history of the comparison instead (`first` values), on which it
    was estimated in the comparison."""
    for first_fit in (2 * h, max(first, 2 * h)):
        windows = max((len(series) - first_fit) // h, 1)
        y = series["y"].to_numpy(dtype=float)[: len(series) - windows * h]
        try:
            fitted = model.fixed_specification(y, freq)
            cv = fitted.cross_validation(
                df=series[["unique_id", "ds", "y"]],
                h=h,
                freq=freq,
                n_windows=windows,
                # the bounds come from the errors (_calibrated_bounds): the
                # optional models, some without intervals, are not asked any
                level=None if model.optional else [level],
            )
            if not model.optional and f"{model.alias}-lo-{level}" not in cv.columns:
                raise ValueError(f"{model.alias} gave no interval.")
            return cv
        except Exception:
            if first_fit >= first:
                raise


MIN_ERRORS_PER_STEP = 5


def _calibrated_bounds(cv: pd.DataFrame, alias: str, level: int) -> pd.DataFrame:
    """Bounds at `level` from the out-of-sample errors actually observed, not
    from the model's own interval (often far too narrow: 43 of 120 points of
    AirPassengers fell outside the 95% interval of AutoCES).

    Forecast ± z × the root mean square error of the same series at the same
    step ahead (the method of upstream TimeCopilot), leaving out the point's own
    error; over all the steps of the series when a step has fewer than
    MIN_ERRORS_PER_STEP other errors.
    """
    cv = cv.copy()
    error = cv["y"] - cv[alias]
    step = cv.groupby(["unique_id", "cutoff"]).cumcount()
    squared = error**2
    by_step = squared.groupby([cv["unique_id"], step])
    by_series = squared.groupby(cv["unique_id"])
    # Leave the point's own error out, so an outlier cannot widen its own bound.
    n_step = by_step.transform("size") - 1
    n_series = by_series.transform("size") - 1
    mean_square = ((by_step.transform("sum") - squared) / n_step).where(
        n_step >= MIN_ERRORS_PER_STEP,
        (by_series.transform("sum") - squared) / n_series,
    )
    rmse = np.sqrt(mean_square)
    z = stats.norm.ppf(0.5 + level / 200)
    cv[f"{alias}-lo-{level}"] = cv[alias] - z * rmse
    cv[f"{alias}-hi-{level}"] = cv[alias] + z * rmse
    return cv


def _out_of_sample_anomalies(dataset, model, level: int) -> pd.DataFrame:
    """Values outside the bounds at `level` (see _calibrated_bounds), over
    rolling windows of one season after the first two seasons of each series:
    each interval is forecast without the values it judges. An Auto model
    chooses its specification once, on those first seasons (a multivariate
    model, on those of all the series side by side)."""
    h = dataset.seasonality
    first_fit = 2 * h
    parts = []
    if model.multivariate:
        if not joint(dataset):
            raise ValueError(usable(dataset, [model])[1])
        n = dataset.df.groupby("unique_id").size().iloc[0]
        windows = max((n - first_fit) // h, 1)
        first = dataset.df.groupby("unique_id").head(n - windows * h)
        Y, X = model.joint_history(first)
        fitted = model.fixed_specification(Y, dataset.freq, X)
        parts.append(
            fitted.cross_validation(
                df=dataset.df[["unique_id", "ds", "y"]],
                h=h,
                freq=dataset.freq,
                n_windows=windows,
                level=[level],
            )
        )
    else:
        held_out = n_windows(dataset) * dataset.h  # the comparison's windows
        for _, series in dataset.df.groupby("unique_id", sort=False):
            first = len(series) - held_out
            parts.append(
                _series_anomalies(model, series, dataset.freq, h, level, first)
            )
    return _flagged(pd.concat(parts, ignore_index=True), model.alias, level)


def _flagged(cv: pd.DataFrame, alias: str, level: int) -> pd.DataFrame:
    """The out-of-sample forecasts of one model with their bounds at `level`
    and the values outside them."""
    lo, hi, flag = f"{alias}-lo-{level}", f"{alias}-hi-{level}", f"{alias}-anomaly"
    cv = _calibrated_bounds(cv, alias, level)
    cv[flag] = (cv["y"] < cv[lo]) | (cv["y"] > cv[hi])
    return cv[["unique_id", "ds", "cutoff", "y", alias, lo, hi, flag]]


COMPARISON_WINDOWS_NOTE = (
    "Anomalies looked for in the comparison windows only: the model could not "
    "be run over the whole history within the time budget."
)


def _anomalies(dataset, model, level: int) -> pd.DataFrame:
    """_out_of_sample_anomalies. For an optional model, within what is left of
    the time budget; else over the windows of the comparison, whose forecasts
    are already known (`attrs["note"]` says so)."""
    if not model.optional:
        return _out_of_sample_anomalies(dataset, model, level)
    cv = getattr(dataset, "cv", None)
    deadline = getattr(dataset, "deadline", None)
    try:
        if deadline is None:
            return _out_of_sample_anomalies(dataset, model, level)
        left = deadline - time.perf_counter()
        return call_until(left, _out_of_sample_anomalies, dataset, model, level)
    except Exception:
        if cv is None or model.alias not in cv.columns:
            raise
    out = _flagged(cv.reset_index(drop=True), model.alias, level)
    out.attrs["note"] = COMPARISON_WINDOWS_NOTE
    return out


def detect(dataset, model, level: int) -> tuple[pd.DataFrame, str]:
    """Points outside the out-of-sample bounds at `level` (see _calibrated_bounds)."""
    anomalies_df = _anomalies(dataset, ready(dataset, model), level)
    alias = model.alias
    anomaly_count = anomalies_df[f"{alias}-anomaly"].sum()
    total_points = len(anomalies_df)
    anomaly_rate = (anomaly_count / total_points) * 100 if total_points > 0 else 0
    output = (
        f"Anomaly detection completed using {alias} model. "
        f"Found {anomaly_count} anomalies out of {total_points} data points "
        f"({anomaly_rate:.1f}% anomaly rate) at {level}% confidence level. "
        f"Anomalies are flagged in the '{alias}-anomaly' column."
    )
    if anomaly_count > 0:
        anomalies = anomalies_df[anomalies_df[f"{alias}-anomaly"]]
        timestamps = list(anomalies["ds"].dt.strftime("%Y-%m-%d").head(10))
        output += f" Anomalies detected at timestamps: {timestamps}"
        if len(anomalies) > 10:
            output += f" and {len(anomalies) - 10} more."
    if note := anomalies_df.attrs.get("note"):
        output += " " + note
    return anomalies_df, output


def factual_text(result) -> dict[str, str]:
    """Report fields rewritten from the numbers only (no LLM text)."""
    out = {}
    if result.features_df is not None and not result.features_df.empty:
        out["tsfeatures_analysis"] = "\n".join(
            f"{uid}: " + ", ".join(f"{k}={v:.4g}" for k, v in row.items())
            for uid, row in result.features_df.iterrows()
        )
    if result.eval_df is not None:
        scores = result.eval_df.drop(columns="metric").iloc[0].sort_values()
        model = result.output.selected_model
        values = ", ".join(f"{m}={v:.4f}" for m, v in scores.items())
        out["model_comparison"] = "\n".join(
            filter(
                None,
                [
                    f"{METRIC} (lower is better): {values}. Lowest: {scores.index[0]}.",
                    getattr(result, "compare_note", None),
                ],
            )
        )
        out["reason_for_selection"] = " ".join(
            filter(
                None,
                [
                    f"{model} has a {METRIC} of {scores[model]:.4f}, against "
                    f"{scores[BASELINE]:.4f} for the {BASELINE} baseline.",
                    after_choice(getattr(result, "cv_df", None), model),
                    WINNER_CURSE,
                ],
            )
        )
    if getattr(result, "forecast_note", None):
        # the estimated model as written by the code (regressors, coefficients
        # with standard errors and p-values, residual tests)
        out["model_details"] = result.forecast_note
    if result.anomalies_df is not None:
        n = len(result.anomalies_df)
        out["anomaly_analysis"] = "; ".join(
            f"{c.removesuffix('-anomaly')}: {int(result.anomalies_df[c].sum())} "
            f"anomalies out of {n} points"
            for c in result.anomalies_df.columns
            if c.endswith("-anomaly")
        )
        if anomaly_note := result.anomalies_df.attrs.get("note"):
            out["anomaly_analysis"] += f". {anomaly_note}"
    return out


def preprocessing(dataset, model) -> str:
    """What was done to the data before the selected model: the dates and the
    values added or filled, then the transformations of the model's wrappers
    (their `preprocessing` tag), each learned in each fit. "None" when the
    model is fitted on y as given."""
    steps = []
    if dataset.dates_added:
        steps.append(
            f"{dataset.dates_added} missing date(s) inside the series added as "
            "missing values (utilsforecast fill_gaps)."
        )
    missing = int(dataset.df["y"].isna().sum())
    if missing:
        steps.append(
            f"y has {missing} missing value(s); the periods with a missing "
            "value are not scored in the comparison."
        )
    m = ready(dataset, model)
    while m is not None:
        if m.preprocessing:
            step = f"{model.alias}: {m.preprocessing}"
            lambdas = getattr(m, "lambdas_", None)
            if lambdas:
                step += (
                    " (lambda of the last fit: "
                    + ", ".join(f"{uid} {lam:.3f}" for uid, lam in lambdas.items())
                    + ")"
                )
            steps.append(step + ".")
        # a wrapper keeps the model it wraps in `model` (a Forecaster)
        inner = getattr(m, "model", None)
        m = inner if isinstance(inner, Forecaster) else None
    return "\n".join(steps) or "None: the model is fitted on y as given."


def report(result) -> str:
    """Markdown report of a mean analysis, from the numbers only (no LLM text)."""
    out = result.output
    lines = [f"# Forecast report: {out.selected_model}", ""]
    lines += ["## Data", out.tsfeatures_analysis, ""]
    if getattr(result, "preprocessing_note", None):
        lines += ["## Preprocessing", result.preprocessing_note, ""]
    lines += [f"## Model comparison ({METRIC}, lower is better)"]
    if result.eval_df is not None:
        lines += ["```", result.eval_df.to_string(index=False), "```"]
    lines += [out.model_comparison, ""]
    lines += ["## Selected model", out.reason_for_selection, ""]
    if getattr(result, "forecast_note", None):
        lines += ["## Estimated model", result.forecast_note, ""]
    lines += ["## Forecast"]
    if result.fcst_df is not None:
        lines += ["```", result.fcst_df.to_string(index=False), "```"]
    lines += ["", "## Anomalies", out.anomaly_analysis]
    return "\n".join(lines)


def plot(df, fcst_df, models, anomalies_df=None):
    """The series and the forecasts of `models` (TimeCopilot's own plot)."""
    return Forecaster.plot(
        df=df, forecasts_df=fcst_df, models=models, engine="matplotlib", max_ids=5
    )


def estimate(
    df: pd.DataFrame, h: int, freq: str, models, design: Design | None = None
) -> tuple:
    """Estimation of the mean on all the data (no forecast evaluation): the
    exogenous columns of `df` enter the models tagged `exogenous` as
    contemporaneous regressors (no lag by h: nothing is forecast). The
    multivariate models estimate the series jointly when there are at least
    two on the same dates. Returns the table and the notes (estimation)."""
    table, notes, residuals = estimation.estimate_models(df, h, freq, models, design)
    cols = [c for c in df.columns if c not in ("unique_id", "ds", "y")]
    # the time-series tests of the data, per series, serve the time-series
    # models; the estimators that do not forecast (panels, IV, DML) treat the
    # series as units and do without them
    if any(m.forecasts for m in models):
        notes = [*notes, *input_tests(df, cols)]
    return table, notes, residuals


def input_tests(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Tests of the data of the estimation, per series: the unit-root tests
    (arch), the breaks of y on the constant and the regressors (Bai-Perron,
    ruptures) with their dates, the variance inflation factors of the
    regressors; and, for series side by side on the same dates, Johansen's
    cointegration rank."""
    lines = [
        "Unit-root tests (null: unit root; KPSS: stationarity; Zivot-Andrews "
        "allows one break):"
    ]
    for uid, s in df.groupby("unique_id", sort=False):
        y = s["y"].to_numpy(dtype=float)
        p = ", ".join(f"{k} p={v:.3f}" for k, v in unit_root_pvalues(y).items())
        lines.append(f"{uid}: {p}")
        X = s[cols].to_numpy(dtype=float) if cols else None
        d = integration_order(y)
        breaks = structural_breaks(
            np.diff(y, n=d), None if X is None else np.diff(X, n=d, axis=0)
        )
        dates = ", ".join(str(s["ds"].iloc[b + d].date()) for b in breaks) or "none"
        lines.append(
            f"{uid}: breaks in the coefficients of y on the constant"
            + (" and the regressors" if cols else "")
            + (f", in differences of order {d} (unit root not rejected)" if d else "")
            + f" (Bai-Perron, BIC): {dates}"
        )
        if len(cols) > 1:
            v = ", ".join(f"{k}={x:.3g}" for k, x in vif(X, cols).items())
            lines.append(f"{uid}: variance inflation factors: {v}")
    wide = df.pivot(index="ds", columns="unique_id", values="y").dropna()
    if wide.shape[1] > 1 and len(wide) > 2 * wide.shape[1] + 10:
        ranks = johansen_ranks(wide)
        lines.append(
            f"Johansen cointegration rank of {', '.join(map(str, wide.columns))} "
            f"at 5%: trace {ranks['trace']}, maximum eigenvalue "
            f"{ranks['max_eigenvalue']}."
        )
    return lines


def mislabelled(text: str, fcst_df) -> list[str]:
    """No label check for the mean: its forecast holds one quantity."""
    return []
