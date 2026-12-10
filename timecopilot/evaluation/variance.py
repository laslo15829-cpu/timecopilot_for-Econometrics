"""Evaluation of the variance target: QLIKE against EWMA on one-day-ahead
forecasts (rolling re-estimation), Diebold-Mariano and MCS, VaR/ES, VaR
backtest, report and plot.

The models are used only through the VolatilityForecaster contract:
`forecast`, `fits_` and `one_step_variance`.
"""

import numpy as np
import pandas as pd
from utilsforecast.evaluation import evaluate

from ..forecaster import TimeCopilotForecaster
from .measures import (
    add_risk_columns,
    backtest_summary,
    check_no_nan,
    describe_fits,
    dm_summary,
    looks_like_prices,
    mcs_summary,
    qlike,
    tail_factors,
    variance_diagnostics,
)

BASELINE = "EWMA"
METRIC = "QLIKE"
KEYWORDS = r"(?i:volatilit|variance|garch|value.at.risk|expected.shortfall)|\bVaR\b"
"""Words that name the variance target in a query (English or French)."""
TEST_DAYS = 250
"""One-day-ahead forecasts used to compare and backtest the models."""
ALPHA = 0.01
"""Tail probability of the VaR and ES returned with the forecast."""


def _n_test(df: pd.DataFrame) -> int:
    """Test days: 250, fewer if the shortest series has less than 500 days."""
    shortest = int(df.groupby("unique_id").size().min())
    return min(TEST_DAYS, shortest - TEST_DAYS)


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
        rows[uid] = pvalues
        tests = ", ".join(f"{k} p={v:.3g}" for k, v in pvalues.items())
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


def one_step_cv(df, models, n_test: int) -> pd.DataFrame:
    """unique_id, ds, cutoff, y and one column per model, for the last n_test days."""
    frames = []
    for _, series in df.groupby("unique_id", sort=False):
        y = series["y"].to_numpy(dtype=float)
        out = series.iloc[-n_test:][["unique_id", "ds"]].copy()
        out["cutoff"] = series["ds"].iloc[-n_test - 1 : -1].to_numpy()
        out["y"] = y[-n_test:]
        for model in models:
            out[model.alias] = model.one_step_variance(y, n_test)[0]
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def compare(dataset, models) -> tuple[pd.DataFrame, pd.DataFrame | None, str]:
    """QLIKE of one-day-ahead forecasts over the last 250 days, with
    Diebold-Mariano and MCS. Short series (< 300 days): cross-validation.

    Returns:
        eval_df, the one-day-ahead forecasts (None for the fallback) and the
        text of the tests.
    """
    aliases = [m.alias for m in models]
    n_test = _n_test(dataset.df)
    if n_test >= 50:
        cv = one_step_cv(dataset.df, models, n_test)
    else:
        cv = TimeCopilotForecaster(models=models).cross_validation(
            df=dataset.df, h=dataset.h, freq=dataset.freq
        )
    eval_df = score(cv, dataset.df, aliases)
    eval_df = eval_df.groupby(["metric"], as_index=False).mean(numeric_only=True)
    if n_test < 50:
        return eval_df, None, ""
    note = (
        f"QLIKE of {n_test} one-day-ahead forecasts per series.\n"
        + dm_summary(cv, eval_df, aliases, baseline=BASELINE)
        + "\n"
        + mcs_summary(cv, aliases)
    )
    return eval_df, cv, note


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


def var_backtest(df, model, n_test: int = TEST_DAYS, alpha: float = ALPHA):
    """One-day-ahead VaR over the last n_test days, and the exceedances.

    Same forecasts as the model comparison (rolling re-estimation); each day's
    VaR and ES use the innovation law estimated for that day.
    """
    alias, pct = model.alias, round(100 * (1 - alpha))
    frames = []
    for _, series in df.groupby("unique_id", sort=False):
        y = series["y"].to_numpy(dtype=float)
        out = series.iloc[-n_test:][["unique_id", "ds", "y"]].copy()
        variance, fits = model.one_step_variance(y, n_test)
        q, es = np.array([tail_factors(fit, alpha) for fit in fits]).T
        sigma = np.sqrt(variance)
        out[alias] = variance
        out[f"{alias}-sigma"] = sigma
        out[f"{alias}-VaR-{pct}"] = -q * sigma
        out[f"{alias}-ES-{pct}"] = -es * sigma
        frames.append(out)
    bt = pd.concat(frames, ignore_index=True)
    bt[f"{alias}-anomaly"] = bt["y"] < -bt[f"{alias}-VaR-{pct}"]
    return bt


def detect(dataset, model, level: int) -> tuple[pd.DataFrame | None, str]:
    """VaR backtest of the model at `level` over the last 250 days."""
    n_test = _n_test(dataset.df)
    if n_test < 50:
        return None, "Series too short for a VaR backtest (need 300 days)."
    alpha = 1 - level / 100
    bt = var_backtest(dataset.df, model, n_test, alpha)
    return bt, backtest_summary(bt, model.alias, alpha)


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
        if cv_df is not None:
            models = list(scores.index)
            n = len(cv_df) // cv_df["unique_id"].nunique()
            comparison = (
                f"{METRIC} of {n} one-day-ahead forecasts per series (lower is "
                f"better): {values}. Lowest: {scores.index[0]}.\n"
                + dm_summary(cv_df, result.eval_df, models, baseline=BASELINE)
                + "\n"
                + mcs_summary(cv_df, models)
            )
        reason = (
            f"{model} has a {METRIC} of {scores[model]:.4f}, against "
            f"{scores[BASELINE]:.4f} for the {BASELINE} baseline; lowest: "
            f"{scores.idxmin()} ({scores.min():.4f}). Diebold-Mariano and MCS "
            "results are in the model comparison above."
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
        anomalies = backtest_summary(bt, bt_model, alpha)
    return {
        "tsfeatures_analysis": features,
        "model_comparison": comparison,
        "reason_for_selection": reason,
        "risk_analysis": risk,
        "anomaly_analysis": anomalies,
    }


def report(result) -> str:
    """Markdown report of a variance analysis: numbers, plus one short reason."""
    out = result.output
    lines = [f"# Volatility report: {out.selected_model}", ""]
    lines += ["## Data and diagnostics", out.tsfeatures_analysis, ""]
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
    lines += [
        "## Limits",
        "Returns are assumed to have zero mean. The VaR is parametric, from the "
        "fitted innovation law. In the model comparison and the backtest, each "
        f"model is re-estimated every day on a rolling window (the returns before "
        f"the last {TEST_DAYS} days, moved one day at a time); AutoGARCH chooses "
        "its specification once, on the first window. Models on log(r**2) "
        "(names ending in Vol) estimate no innovation law: their VaR uses the "
        "normal law.",
    ]
    return "\n".join(lines)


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
