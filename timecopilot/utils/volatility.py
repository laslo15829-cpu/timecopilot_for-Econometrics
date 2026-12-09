"""Helpers for the variance target: input check, risk measures, tests, plot."""

import numpy as np
import pandas as pd
from arch.univariate import Normal, SkewStudent, StudentsT


def looks_like_prices(y) -> bool:
    """True when a series looks like prices rather than returns."""
    y = np.asarray(y, dtype=float)
    if len(y) < 3 or not (y > 0).all():
        return False
    return bool(np.corrcoef(y[:-1], y[1:])[0, 1] > 0.9)


def price_warning(df: pd.DataFrame) -> str:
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


def _innovation_law(params: dict | None):
    """The arch distribution of the fitted model, and its parameters."""
    params = params or {}
    if "eta" in params and "lambda" in params:
        return SkewStudent(), [params["eta"], params["lambda"]]
    if "nu" in params:
        return StudentsT(), [params["nu"]]
    return Normal(), []


def add_risk_columns(fcst_df, model, params_by_id, alpha=0.01):
    """Add sigma, VaR and ES columns (positive losses, zero-mean returns)."""
    out = fcst_df.copy()
    pct = round(100 * (1 - alpha))
    q, es = {}, {}
    for uid in out["unique_id"].unique():
        dist, p = _innovation_law(params_by_id.get(uid))
        q[uid] = float(dist.ppf(alpha, p))
        es[uid] = float(dist.partial_moment(1, q[uid], p)) / alpha
    sigma = np.sqrt(out[model])
    out[f"{model}-sigma"] = sigma
    out[f"{model}-VaR-{pct}"] = -out["unique_id"].map(q) * sigma
    out[f"{model}-ES-{pct}"] = -out["unique_id"].map(es) * sigma
    return out


def persistence(params: dict) -> float:
    """alpha + beta + gamma / 2 of a GARCH or GJR; beta alone for an EGARCH."""

    def total(prefix):
        return sum(v for k, v in params.items() if k.startswith(prefix))

    if params.get("egarch"):
        return total("beta")
    return total("alpha") + total("beta") + total("gamma") / 2


def half_life(p: float) -> float:
    """Number of periods for a variance shock to lose half its effect."""
    return float(np.log(0.5) / np.log(p)) if 0 < p < 1 else float("inf")


def describe_params(params_by_id: dict) -> str:
    """One line per series: parameters, persistence and half-life."""
    lines = []
    for uid, p in params_by_id.items():
        if not p:
            lines.append(f"{uid}: fallback to the sample variance (no fit)")
            continue
        pers = persistence(p)
        values = ", ".join(f"{k}={v:.4f}" for k, v in p.items())
        lines.append(
            f"{uid}: {values}; persistence={pers:.4f}; "
            f"half-life={half_life(pers):.1f} periods"
        )
    return "Fitted parameters:\n" + "\n".join(lines)


def volatility_report(result) -> str:
    """Markdown report of a variance analysis, always in the same order."""
    out = result.output
    lines = [f"# Volatility report: {out.selected_model}", ""]
    lines += ["## Data and diagnostics", out.tsfeatures_analysis, ""]
    lines += ["## Model comparison (QLIKE, lower is better)"]
    if result.eval_df is not None:
        lines += ["```", result.eval_df.to_string(index=False), "```"]
    lines += [out.model_comparison, ""]
    lines += ["## Selected model", out.reason_for_selection, out.model_details]
    if getattr(result, "fitted_params", None):
        lines += ["", describe_params(result.fitted_params)]
    lines += ["", "## Forecast and risk"]
    if result.fcst_df is not None:
        lines += ["```", result.fcst_df.to_string(index=False), "```"]
    lines += [out.risk_analysis or "", out.forecast_analysis, ""]
    lines += ["## VaR backtest", out.anomaly_analysis, ""]
    lines += [
        "## Limits",
        "Returns are assumed to have zero mean. The VaR is parametric, from the "
        "fitted innovation law; in the backtest, the law is the one fitted on "
        "the last window.",
    ]
    return "\n".join(lines)


def factual_text(result) -> dict[str, str]:
    """Factual text for the variance target, built only from the numbers.

    Replaces the LLM's free text in tsfeatures_analysis, model_comparison and
    risk_analysis, so that these fields never contain an interpretation.
    """
    features = "No time series features computed."
    if result.features_df is not None and not result.features_df.empty:
        features = "\n".join(
            f"{uid}: " + ", ".join(f"{k}={v:.4g}" for k, v in row.items())
            for uid, row in result.features_df.iterrows()
        )
    comparison = "No cross-validation."
    if result.eval_df is not None:
        scores = result.eval_df.drop(columns="metric").iloc[0].sort_values()
        values = ", ".join(f"{m}={v:.4f}" for m, v in scores.items())
        comparison = f"QLIKE (lower is better): {values}. Lowest: {scores.index[0]}."
    risk = "No forecast."
    fcst, params = result.fcst_df, result.fitted_params
    if fcst is not None and params is not None:
        model = result.output.selected_model
        var_col = next(c for c in fcst.columns if c.startswith(f"{model}-VaR-"))
        es_col = next(c for c in fcst.columns if c.startswith(f"{model}-ES-"))
        lines = [describe_params(params)]
        for uid, g in fcst.groupby("unique_id", sort=False):
            for _, row in g.iloc[[0, -1]].iterrows():
                lines.append(
                    f"{uid} {row['ds']:%Y-%m-%d}: sigma={row[f'{model}-sigma']:.4f}, "
                    f"{var_col}={row[var_col]:.4f}, {es_col}={row[es_col]:.4f}"
                )
        risk = "\n".join(lines)
    return {
        "tsfeatures_analysis": features,
        "model_comparison": comparison,
        "risk_analysis": risk,
    }
