"""Helpers for the variance target: input check, risk measures, tests, plot."""

import numpy as np
import pandas as pd
from arch.univariate import Normal, SkewStudent, StudentsT
from scipy import stats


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
    """Markdown report of a variance analysis: numbers, plus one short reason."""
    out = result.output
    lines = [f"# Volatility report: {out.selected_model}", ""]
    lines += ["## Data and diagnostics", out.tsfeatures_analysis, ""]
    lines += ["## Model comparison (QLIKE, lower is better)"]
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
        cv_df = getattr(result, "cv_df", None)
        if cv_df is not None:
            models = list(scores.index)
            n = len(cv_df) // cv_df["unique_id"].nunique()
            comparison = (
                f"QLIKE of {n} one-day-ahead forecasts per series (lower is "
                f"better): {values}. Lowest: {scores.index[0]}.\n"
                + dm_summary(cv_df, result.eval_df, models)
                + "\n"
                + mcs_summary(cv_df, models)
            )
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


def qlike_pointwise(y, variance) -> np.ndarray:
    """QLIKE loss at each date, the same formula as experiment_handler.qlike."""
    variance = np.asarray(variance, dtype=float)
    return np.log(variance) + np.asarray(y, dtype=float) ** 2 / variance


def _arch_spec(model) -> dict:
    """arch_model arguments of a GARCH, or of the specification AutoGARCH chose."""
    if hasattr(model, "selected_"):
        vol, p, q, dist = model.selected_
        return {
            "mean": model.mean,
            "vol": "EGARCH" if vol == "EGARCH" else "GARCH",
            "p": p,
            "o": 1 if vol == "GJR" else 0,
            "q": q,
            "dist": dist,
        }
    return {
        "mean": model.mean,
        "lags": model.lags,
        "vol": model.vol,
        "p": model.p,
        "o": model.o,
        "q": model.q,
        "power": model.power,
        "dist": model.dist,
    }


def one_step_forecasts(model, y, n_test: int) -> np.ndarray:
    """One-day-ahead variance forecasts of the last n_test returns.

    The model is estimated once on y[:-n_test]. Its parameters then stay fixed
    while the variance filter runs over the test period, using the observed
    returns (arch: forecast with start=).
    """
    from arch import arch_model

    y = np.asarray(y, dtype=float)
    split = len(y) - n_test
    if hasattr(model, "lam"):  # EWMA: the recursion itself, nothing to estimate
        sigma2 = np.var(y[:30], ddof=1)
        out = np.empty(n_test)
        for t, r in enumerate(y[:-1]):
            sigma2 = model.lam * sigma2 + (1 - model.lam) * r**2
            if t + 1 >= split:
                out[t + 1 - split] = sigma2
        return out
    model._forecast_variance(y[:split], 1)  # estimation part only
    params = [v for k, v in model._last_params.items() if k != "egarch"]
    fixed = arch_model(y, rescale=False, **_arch_spec(model)).fix(params)
    fcst = fixed.forecast(start=split - 1, horizon=1, reindex=False)
    return fcst.variance.to_numpy()[:-1, 0]  # the last row is beyond the data


def one_step_cv(df, models, n_test: int) -> pd.DataFrame:
    """unique_id, ds, cutoff, y and one column per model, for the last n_test days."""
    frames = []
    for _, series in df.groupby("unique_id", sort=False):
        y = series["y"].to_numpy(dtype=float)
        out = series.iloc[-n_test:][["unique_id", "ds"]].copy()
        out["cutoff"] = series["ds"].iloc[-n_test - 1 : -1].to_numpy()
        out["y"] = y[-n_test:]
        for model in models:
            out[model.alias] = one_step_forecasts(model, y, n_test)
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def mcs_summary(cv_df, models, size: float = 0.10) -> str:
    """Hansen's Model Confidence Set (arch.bootstrap.MCS) on the QLIKE losses."""
    from arch.bootstrap import MCS

    losses = pd.DataFrame({m: qlike_pointwise(cv_df["y"], cv_df[m]) for m in models})
    # Models with identical forecasts (AutoGARCH choosing the GARCH(1,1)) have a
    # zero loss difference, which MCS cannot handle: test one of each group.
    same = {
        m: next(k for k in models if np.allclose(losses[k], losses[m])) for m in models
    }
    unique = list(dict.fromkeys(same.values()))
    if len(unique) == 1:
        pvalue = pd.Series(1.0, index=unique)
    else:
        mcs = MCS(losses[unique], size=size, seed=0)
        mcs.compute()
        pvalue = mcs.pvalues["Pvalue"]
    pvalues = {m: float(pvalue[same[m]]) for m in models}
    included = [m for m in models if pvalues[m] >= size]
    text = ", ".join(f"{m} p={p:.3f}" for m, p in sorted(pvalues.items()))
    return (
        f"Model Confidence Set at {1 - size:.0%}: {', '.join(included)}. "
        f"MCS p-values: {text}"
    )


def dm_summary(cv_df, eval_df, models, h: int = 1) -> str:
    """Diebold-Mariano tests (dieboldmariano package, Harvey correction) of the
    best model against the runner-up and against EWMA, on the QLIKE loss."""
    from dieboldmariano import ZeroVarianceException, dm_test

    def qlike_loss(y, variance):
        return np.log(variance) + y**2 / variance

    scores = {m: float(eval_df[m].iloc[0]) for m in models}
    ranked = sorted(scores, key=scores.get)
    best = ranked[0]
    y = cv_df["y"].tolist()
    same = [m for m in ranked[1:] if np.allclose(cv_df[m], cv_df[best])]
    lines = [f"{m} gives the same forecasts as {best}" for m in same]
    different = [m for m in ranked[1:] if m not in same]
    for other in dict.fromkeys(different[:1] + ["EWMA"]):
        if other == best or other in same or other not in scores:
            continue
        try:
            stat, p = dm_test(
                y,
                cv_df[best].tolist(),
                cv_df[other].tolist(),
                loss=qlike_loss,
                h=h,
                variance_estimator="bartlett",
            )
        except ZeroVarianceException:
            stat, p = 0.0, 1.0
        lines.append(
            f"Diebold-Mariano {best} vs {other}: stat={stat:.2f}, p-value={p:.3f}"
        )
    return "\n".join(lines)


def variance_diagnostics(y, lags: int = 10) -> dict[str, float]:
    """p-values of the tests run before modelling a variance."""
    from arch.unitroot import ADF, KPSS
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

    y = np.asarray(y, dtype=float)
    return {
        "arch_lm": float(het_arch(y - y.mean(), nlags=lags)[1]),
        "ljungbox_y": float(acorr_ljungbox(y, lags=[lags])["lb_pvalue"].iloc[0]),
        "ljungbox_y2": float(acorr_ljungbox(y**2, lags=[lags])["lb_pvalue"].iloc[0]),
        "adf": float(ADF(y).pvalue),
        "kpss": float(KPSS(y).pvalue),
        "jarque_bera": float(stats.jarque_bera(y).pvalue),
    }
