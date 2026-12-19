"""Statistical measures, with no knowledge of the agent nor of the models:
losses, forecast comparison tests, VaR/ES, VaR backtest tests, diagnostics."""

import numpy as np
import pandas as pd
from arch.univariate import GeneralizedError, Normal, SkewStudent, StudentsT
from scipy import stats
from scipy.special import xlogy

# --- losses -----------------------------------------------------------------


VERDICT_LEVEL = 0.05
"""Level of the test results stated by rule in the texts (`verdict`)."""


def verdict(p: float, level: float = VERDICT_LEVEL) -> str:
    """The result of a test, by rule from its p-value: "H0 rejected at 5%" or
    "H0 not rejected at 5%" ("" for a test that did not run). The texts state
    test results this way only; the LLM may not (see guards.VERDICT_WORDS)."""
    if p is None or not np.isfinite(p):
        return ""
    word = "rejected" if p < level else "not rejected"
    return f"H0 {word} at {100 * level:g}%"


def per_metric(eval_df: pd.DataFrame) -> pd.DataFrame:
    """Scores averaged over the series, one row per metric. The ids are
    dropped first: numeric ids (a CSV with ids 0, 1...) were averaged with
    the scores as if they were a model."""
    eval_df = eval_df.drop(columns="unique_id", errors="ignore")
    return eval_df.groupby(["metric"], as_index=False).mean(numeric_only=True)


def check_no_nan(forecast_df: pd.DataFrame, models: list[str]) -> None:
    """ValueError if a model has missing forecasts (they would bias the scores)."""
    for model in models:
        if forecast_df[model].isna().sum() > 0:
            print(forecast_df.loc[forecast_df[model].isna()]["unique_id"].unique())
            raise ValueError(f"model {model} has NaN values")


def qlike_pointwise(y, variance) -> np.ndarray:
    """QLIKE loss at each date, with y**2 as realized variance."""
    variance = np.asarray(variance, dtype=float)
    return np.log(variance) + np.asarray(y, dtype=float) ** 2 / variance


def qlike(
    df: pd.DataFrame,
    models: list[str],
    id_col: str = "unique_id",
    target_col: str = "y",
    cutoff_col: str = "cutoff",
) -> pd.DataFrame:
    """Mean QLIKE per series, in the format of utilsforecast.evaluate."""
    res = df[[id_col]].copy()
    for model in models:
        res[model] = qlike_pointwise(df[target_col], df[model])
    return res.groupby(id_col, observed=True)[models].mean().reset_index()


# --- comparison of forecasts ------------------------------------------------


def qlike_losses(cv_df, models) -> pd.DataFrame:
    """QLIKE loss of each forecast, one column per model."""
    return pd.DataFrame({m: qlike_pointwise(cv_df["y"], cv_df[m]) for m in models})


def mcs_summary(cv_df, models, size: float = 0.10, losses=None) -> str:
    """Hansen's Model Confidence Set (arch.bootstrap.MCS) on the pointwise
    losses (default: QLIKE), one column per model."""
    from arch.bootstrap import MCS

    losses = qlike_losses(cv_df, models) if losses is None else losses
    # A model with a non-finite loss (a zero or missing variance forecast) has
    # no mean loss to compare: it is named and left out of the set.
    broken = [m for m in models if not np.isfinite(losses[m]).all()]
    models = [m for m in models if m not in broken]
    note = (
        f" Left out of the MCS (non-finite losses): {', '.join(broken)}."
        if broken
        else ""
    )
    if not models:
        return "Model Confidence Set: no model with finite losses." + note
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
        f"MCS p-values: {text}" + note
    )


def dm_summary(
    cv_df, eval_df, models, baseline: str = "EWMA", h: int = 1, losses=None
) -> str:
    """Diebold-Mariano tests (dieboldmariano package, Harvey correction) of the
    best model against the runner-up and against the baseline, on the
    pointwise losses (default: QLIKE), one column per model."""
    from dieboldmariano import ZeroVarianceException, dm_test

    losses = qlike_losses(cv_df, models) if losses is None else losses
    scores = {m: float(eval_df[m].iloc[0]) for m in models}
    ranked = sorted(scores, key=scores.__getitem__)
    best = ranked[0]
    # dm_test applies loss(actual, forecast) to each point: with the losses
    # already computed, the "forecasts" are the losses and loss() returns them.
    zeros = [0.0] * len(losses)
    same = [m for m in ranked[1:] if np.allclose(cv_df[m], cv_df[best])]
    lines = [f"{m} gives the same forecasts as {best}" for m in same]
    different = [m for m in ranked[1:] if m not in same]
    for other in dict.fromkeys(different[:1] + [baseline]):
        if other == best or other in same or other not in scores:
            continue
        try:
            stat, p = dm_test(
                zeros,
                losses[best].tolist(),
                losses[other].tolist(),
                loss=lambda _, loss: loss,
                h=h,
                variance_estimator="bartlett",
            )
        except ZeroVarianceException:
            stat, p = 0.0, 1.0
        except (ValueError, ZeroDivisionError):
            # too few forecasts for the horizon (the Harvey correction needs
            # more points than 2h): no test rather than a crash
            lines.append(
                f"Diebold-Mariano {best} vs {other}: not computed (too few "
                f"forecasts, {len(losses)}, for a horizon of {h})"
            )
            continue
        lines.append(
            f"Diebold-Mariano {best} vs {other}: stat={stat:.2f}, p-value={p:.3f} "
            f"(H0 equal accuracy; {verdict(p)})"
        )
    return "\n".join(lines)


# --- risk measures ----------------------------------------------------------

_LAWS = {
    "normal": (Normal, ()),
    "t": (StudentsT, ("nu",)),
    "skewt": (SkewStudent, ("eta", "lambda")),
    "ged": (GeneralizedError, ("nu",)),
}


def innovation_law(fit):
    """The arch distribution of a VolatilityFit, and its parameters."""
    if fit is None or not fit.params:
        return Normal(), []
    law, names = _LAWS[fit.dist]
    return law(), [fit.params[n] for n in names]


def tail_factors(fit, alpha: float) -> tuple[float, float]:
    """VaR and ES of a unit-variance innovation of the fit's law, at alpha
    (negative numbers: the alpha-quantile and the mean beyond it)."""
    dist, p = innovation_law(fit)
    q = float(dist.ppf(alpha, p))
    return q, float(dist.partial_moment(1, q, p)) / alpha


def mean_path(fit, h: int) -> np.ndarray:
    """The forecast mean of the returns over h steps (zeros for a zero-mean
    model or the fallback)."""
    if fit is None or not fit.mean_forecast:
        return np.zeros(h)
    return np.asarray(fit.mean_forecast[:h], dtype=float)


def add_risk_columns(fcst_df, model, fits_by_id, alpha=0.01):
    """Add sigma, VaR and ES columns (positive losses). The quantile of the
    returns is mean + sigma * the innovation quantile; the mean is zero
    unless the model forecasts one (AR, HAR, in-mean)."""
    out = fcst_df.copy()
    pct = round(100 * (1 - alpha))
    factors = {
        uid: tail_factors(fits_by_id.get(uid), alpha)
        for uid in out["unique_id"].unique()
    }
    mean = np.concatenate(
        [
            mean_path(fits_by_id.get(uid), len(g))
            for uid, g in out.groupby("unique_id", sort=False)
        ]
    )
    out = pd.concat(
        [g for _, g in out.groupby("unique_id", sort=False)], ignore_index=True
    )
    sigma = np.sqrt(out[model])
    out[f"{model}-mean"] = mean
    out[f"{model}-sigma"] = sigma
    q = out["unique_id"].map(lambda u: factors[u][0])
    es = out["unique_id"].map(lambda u: factors[u][1])
    out[f"{model}-VaR-{pct}"] = -(mean + q * sigma)
    out[f"{model}-ES-{pct}"] = -(mean + es * sigma)
    return out


def half_life(p: float) -> float:
    """Number of periods for a variance shock to lose half its effect."""
    if not np.isfinite(p):
        return float("nan")
    return float(np.log(0.5) / np.log(p)) if 0 < p < 1 else float("inf")


def _describe_param(fit, name: str) -> str:
    """name=value, with its standard error and p-value when the model has them."""
    text = f"{name}={fit.params[name]:.4f}"
    if name in fit.std_errors:
        text += f" (s.e. {fit.std_errors[name]:.4f}, p={fit.pvalues[name]:.3f})"
    return text


def describe_fits(fits_by_id: dict) -> str:
    """One line per series: parameters (with standard errors and p-values when
    estimated by likelihood), persistence and half-life."""
    lines = []
    for uid, fit in fits_by_id.items():
        if fit.fallback or not fit.params:
            lines.append(f"{uid}: fallback to the sample variance (no fit)")
            continue
        values = ", ".join(_describe_param(fit, k) for k in fit.params)
        if not fit.std_errors:
            values += (
                " (no standard errors: parameters set or not estimated by likelihood)"
            )
        if np.isfinite(fit.persistence):
            tail = (
                f"persistence={fit.persistence:.4f}; "
                f"half-life={half_life(fit.persistence):.1f} periods"
            )
        else:
            tail = "persistence: n/a (no simple formula for this model)"
        bound = getattr(fit, "at_bound", ())
        if bound:
            tail += (
                f"; at a bound of its space: {', '.join(bound)} (its standard "
                "error and p-value are not valid there)"
            )
        lines.append(f"{uid}: {values}; {tail}")
    return "Fitted parameters:\n" + "\n".join(lines)


# --- VaR backtest -----------------------------------------------------------


def christoffersen(hits) -> tuple[float, float]:
    """Christoffersen test: are VaR exceedances independent over time?"""
    h = np.asarray(hits, dtype=int)
    prev, cur = h[:-1], h[1:]
    n00 = int(((prev == 0) & (cur == 0)).sum())
    n01 = int(((prev == 0) & (cur == 1)).sum())
    n10 = int(((prev == 1) & (cur == 0)).sum())
    n11 = int(((prev == 1) & (cur == 1)).sum())
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(len(cur), 1)
    ll_indep = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_markov = (
        xlogy(n00, 1 - pi0) + xlogy(n01, pi0) + xlogy(n10, 1 - pi1) + xlogy(n11, pi1)
    )
    lr = -2 * (ll_indep - ll_markov)
    return float(lr), float(stats.chi2.sf(lr, 1))


def backtest_summary(bt_df, model: str, alpha: float) -> str:
    """Exceedance count, Kupiec and Christoffersen p-values per series."""
    from vartests import kupiec_test

    lines = [f"VaR {100 * (1 - alpha):.0f}% backtest of {model}, one day ahead:"]
    for uid, s in bt_df.groupby("unique_id", sort=False):
        hits = s[f"{model}-anomaly"].to_numpy()
        p_uc = kupiec_test(hits, risk_conf_level=1 - alpha)["p-value"]
        _, p_ind = christoffersen(hits)
        lines.append(
            f"{uid}: {int(hits.sum())} exceedances out of {len(hits)} days "
            f"(expected {alpha * len(hits):.1f}); Kupiec p={p_uc:.3f} "
            f"({verdict(p_uc)}); Christoffersen p={p_ind:.3f} ({verdict(p_ind)})"
        )
    return "\n".join(lines)


# --- diagnostics and input check --------------------------------------------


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


def looks_like_prices(y) -> bool:
    """True when a series looks like prices rather than returns."""
    y = np.asarray(y, dtype=float)
    if len(y) < 3 or not (y > 0).all():
        return False
    return bool(np.corrcoef(y[:-1], y[1:])[0, 1] > 0.9)


# --- Granger causality -------------------------------------------------------

SIGNIFICANCE = 0.05
"""Level of the unit-root test that decides whether to difference before a
Granger test."""


def granger_pvalue(y, x) -> tuple[float, int, bool]:
    """p-value of the Granger test "x does not cause y" (statsmodels VAR,
    test_causality, F form), the lag order chosen by AIC up to Schwert's
    maximum lag, and whether the series were differenced (when the ADF test
    does not reject a unit root in either)."""
    from arch.unitroot import ADF
    from statsmodels.tsa.api import VAR

    from ..models.econometrics import var_max_lags

    data = np.column_stack([np.asarray(y, float), np.asarray(x, float)])
    diff = any(ADF(data[:, k]).pvalue > SIGNIFICANCE for k in range(2))
    if diff:
        data = np.diff(data, axis=0)
    res = VAR(data).fit(maxlags=var_max_lags(len(data), 2), ic="aic")
    lags = max(res.k_ar, 1)
    if res.k_ar == 0:
        res = VAR(data).fit(1)
    test = res.test_causality(caused=0, causing=[1], kind="f")
    return float(test.pvalue), lags, diff


MAX_INTEGRATION = 2
"""Highest order of integration tested (I(2) covers prices in levels with a
changing growth rate; macroeconomic series are rarely beyond)."""


def integration_order(x) -> int:
    """Number of differences after which the ADF test (arch) rejects a unit
    root at SIGNIFICANCE, at most MAX_INTEGRATION."""
    from arch.unitroot import ADF

    x = np.asarray(x, float)
    for d in range(MAX_INTEGRATION):
        if ADF(np.diff(x, n=d) if d else x).pvalue <= SIGNIFICANCE:
            return d
    return MAX_INTEGRATION


def toda_yamamoto_pvalue(y, x) -> tuple[float, int, int]:
    """Toda-Yamamoto (1995) test of "x does not cause y", valid whatever the
    orders of integration and cointegration: a VAR in levels with p + d_max
    lags (p chosen by AIC up to Schwert's maximum lag, d_max the highest order
    of integration of the two series), and a Wald test (chi-squared) on the
    first p lags of x only in the equation of y (statsmodels OLS). Returns
    the p-value, p and d_max."""
    import statsmodels.api as sm
    from statsmodels.tsa.api import VAR

    from ..models.econometrics import var_max_lags

    y = np.asarray(y, float)
    x = np.asarray(x, float)
    d_max = max(integration_order(y), integration_order(x))
    levels = np.column_stack([y, x])
    p = max(VAR(levels).fit(maxlags=var_max_lags(len(y), 2), ic="aic").k_ar, 1)
    k = p + d_max
    frame = pd.DataFrame({"y": y, "x": x})
    lags = pd.concat(
        {f"{c}_L{i}": frame[c].shift(i) for c in ("y", "x") for i in range(1, k + 1)},
        axis=1,
    )
    data = pd.concat([frame["y"], lags], axis=1).dropna()
    res = sm.OLS(data["y"], sm.add_constant(data.drop(columns="y"))).fit()
    test = res.wald_test(
        ", ".join(f"x_L{i} = 0" for i in range(1, p + 1)), scalar=True, use_f=False
    )
    return float(test.pvalue), p, d_max


def _granger_line(y, x) -> str:
    """Both Granger tests of "x does not cause y", as one line."""
    p, lags, diff = granger_pvalue(y, x)
    how = "first differences" if diff else "levels"
    ty, p_ty, d_max = toda_yamamoto_pvalue(y, x)
    return (
        f"p={p:.3f} ({lags} lag(s), {how}; {verdict(p)}); Toda-Yamamoto "
        f"p={ty:.3f} ({p_ty} lag(s) + {d_max} extra; {verdict(ty)})"
    )


def granger_summary(df: pd.DataFrame, exog_df: pd.DataFrame) -> str:
    """Granger test of each exogenous column against y, per series."""
    data = df.merge(exog_df, on=["unique_id", "ds"])
    cols = [c for c in exog_df.columns if c not in ("unique_id", "ds")]
    lines = ['Granger causality (null: "x does not cause y"):']
    for uid, s in data.groupby("unique_id", sort=False):
        for c in cols:
            lines.append(f"{uid}: {c} {_granger_line(s['y'], s[c])}")
    return "\n".join(lines)


def granger_pairs(df: pd.DataFrame) -> str:
    """Granger test of every ordered pair of series of a panel observed on
    the same dates ("b does not cause a")."""
    wide = df.pivot(index="ds", columns="unique_id", values="y")
    lines = ['Granger causality between the series (null: "b does not cause a"):']
    for a in wide.columns:
        for b in wide.columns:
            if a != b:
                lines.append(f"{b} -> {a}: {_granger_line(wide[a], wide[b])}")
    return "\n".join(lines)


# --- residual analysis ---------------------------------------------------------

RESIDUAL_LAGS = 10
"""Lags of the Ljung-Box and ARCH-LM tests of the residuals, at most n / 5 (the
same textbook rule as the input diagnostics)."""

MAX_WHITE_REGRESSORS = 5
"""White's test regresses the squared residuals on the regressors, their
squares and cross products: beyond 5 regressors (20 terms with the constant)
it loses its power on the samples of this tool, and only Breusch-Pagan runs."""


def _heteroskedasticity(out: dict, e: np.ndarray, X: np.ndarray) -> None:
    """Breusch-Pagan, and White up to MAX_WHITE_REGRESSORS (statsmodels)."""
    from statsmodels.stats.diagnostic import het_breuschpagan, het_white

    bp = het_breuschpagan(e, X)
    out["breusch_pagan"] = (float(bp[0]), float(bp[1]))
    if 1 < X.shape[1] <= MAX_WHITE_REGRESSORS + 1:
        wh = het_white(e, X)
        out["white"] = (float(wh[0]), float(wh[1]))


def residual_tests(
    resid,
    regressors=None,
    standardized: bool = False,
    ols: bool = False,
    n_params: int = 0,
    lags: int | None = None,
    ordered: bool = True,
) -> dict[str, tuple[float, float]]:
    """Tests of the residuals of an estimated model, {name: (statistic,
    p-value)} (p-value nan for Durbin-Watson, which has no p-value in
    statsmodels). All from statsmodels and scipy:

    - ljungbox: no autocorrelation left (Ljung-Box);
    - ljungbox_squared: no autocorrelation of the squares (McLeod-Li);
    - arch_lm: no ARCH effect left (Engle's LM test);
    - jarque_bera: normality;
    - durbin_watson: first-order autocorrelation (raw residuals only);
    - breusch_pagan and white: homoskedasticity against the regressors (when
      the model has regressors; `regressors` holds the constant);
    - cusum: stable coefficients (Ploberger-Kramer CUSUM of least-squares
      residuals, `ols` only).

    `standardized`: residuals divided by their conditional standard deviation
    (variance models), for which the test of the squares and the ARCH-LM test
    check that the model captured the clustering."""
    from statsmodels.stats.diagnostic import (
        acorr_ljungbox,
        breaks_cusumolsresid,
        het_arch,
    )
    from statsmodels.stats.stattools import durbin_watson

    e = np.asarray(resid, dtype=float)
    keep = np.isfinite(e)
    e = e[keep]
    lags = lags or max(1, min(RESIDUAL_LAGS, len(e) // 5))
    out = {}
    if not ordered:
        # stacked panel residuals: no time order, only the tests that need none
        jb = stats.jarque_bera(e)
        out["jarque_bera"] = (float(jb.statistic), float(jb.pvalue))
        if regressors is not None:
            _heteroskedasticity(out, e, np.asarray(regressors, dtype=float)[keep])
        return out
    for name, series in (("ljungbox", e), ("ljungbox_squared", e**2)):
        lb = acorr_ljungbox(series, lags=[lags])
        out[name] = (float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0]))
    lm, lm_p, _, _ = het_arch(e, nlags=lags)
    out["arch_lm"] = (float(lm), float(lm_p))
    jb = stats.jarque_bera(e)
    out["jarque_bera"] = (float(jb.statistic), float(jb.pvalue))
    if not standardized:
        out["durbin_watson"] = (float(durbin_watson(e)), float("nan"))
    if regressors is not None:
        _heteroskedasticity(out, e, np.asarray(regressors, dtype=float)[keep])
    if ols:
        stat, p, _ = breaks_cusumolsresid(e, ddof=n_params)
        out["cusum"] = (float(stat), float(p))
    return out


RESIDUAL_NULLS = {
    "ljungbox": "no autocorrelation",
    "ljungbox_squared": "no autocorrelation of the squares",
    "arch_lm": "no ARCH effect",
    "jarque_bera": "normality",
    "breusch_pagan": "homoskedasticity",
    "white": "homoskedasticity",
    "cusum": "stable coefficients",
    "driscoll_kraay": "zero coefficient, Driscoll-Kraay standard errors",
    "robust": "zero coefficient, robust standard errors (QMLE or Newey-West)",
    "wild_bootstrap": "zero coefficient, wild cluster bootstrap",
    "poolability": "no fixed effects (pooled OLS valid)",
    "first_stage_f": "irrelevant instruments (first-stage coefficients zero)",
    "wu_hausman": "exogenous treatment",
    "wooldridge_overid": "valid overidentifying restrictions",
    "sargan": "valid overidentifying restrictions",
    "anderson_rubin": "zero effect, robust to weak instruments",
    "rank_cragg_donald": "underidentification",
}
"""Null hypothesis of each residual test, for the text."""


# --- out-of-sample forecast errors -------------------------------------------


def _mincer_zarnowitz(y: np.ndarray, f: np.ndarray, lags: int) -> float:
    """p-value of a = 0 and b = 1 in y = a + b * f (Newey-West standard
    errors); nan when the forecast does not vary (a constant forecast, e.g.
    ConstantVariance or ZeroModel, leaves b unidentified)."""
    if np.ptp(f) == 0:
        return float("nan")
    mz = _hac_ols(y, np.column_stack([np.ones(len(f)), f]), lags)
    return float(mz.wald_test((np.eye(2), np.array([0.0, 1.0])), scalar=True).pvalue)


def _hac_ols(y: np.ndarray, X: np.ndarray, lags: int):
    """OLS with Newey-West (HAC) standard errors (statsmodels)."""
    import statsmodels.api as sm

    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": max(lags, 1)})


def error_tests(y, forecast, h: int = 1) -> dict[str, float]:
    """Tests of out-of-sample forecasts of the mean, with Newey-West standard
    errors over h - 1 lags (the errors of an h-step forecast overlap):

    - bias: mean error, and the p-value of "the mean error is 0";
    - mincer_zarnowitz: p-value of the joint test a = 0 and b = 1 in
      y = a + b * forecast + e (Mincer and Zarnowitz, 1969): an efficient
      forecast is neither biased nor too timid nor too bold."""
    y = np.asarray(y, dtype=float)
    f = np.asarray(forecast, dtype=float)
    keep = np.isfinite(y) & np.isfinite(f)
    y, f = y[keep], f[keep]
    e = y - f
    bias = _hac_ols(e, np.ones((len(e), 1)), h - 1)
    return {
        "bias": float(e.mean()),
        "bias_pvalue": float(bias.pvalues[0]),
        "mincer_zarnowitz_pvalue": _mincer_zarnowitz(y, f, h - 1),
    }


def variance_error_tests(returns, variance, lags: int = RESIDUAL_LAGS) -> dict:
    """Calibration tests of one-step-ahead variance forecasts on the realized
    returns:

    - z2_mean: mean of the squared standardized returns r^2 / variance, 1 for
      a well-scaled forecast, and the p-value of "it is 1" (Newey-West);
    - ljungbox_z2: p-value of "no autocorrelation of r^2 / variance" (the
      forecast left no volatility clustering).

    No Mincer-Zarnowitz regression of r^2 on the variance: with daily
    squared returns as the proxy and fat tails it rejects a correct model
    about one time in eight at 5% (simulation in the PR 12 guide)."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    r = np.asarray(returns, dtype=float)
    v = np.asarray(variance, dtype=float)
    keep = np.isfinite(r) & np.isfinite(v) & (v > 0)
    r, v = r[keep], v[keep]
    z2 = r**2 / v
    scale = _hac_ols(z2 - 1.0, np.ones((len(z2), 1)), lags)
    lb = acorr_ljungbox(z2, lags=[max(1, min(lags, len(z2) // 5))])
    return {
        "z2_mean": float(z2.mean()),
        "z2_mean_pvalue": float(scale.pvalues[0]),
        "ljungbox_z2_pvalue": float(lb["lb_pvalue"].iloc[0]),
    }


def error_table(cv_df: pd.DataFrame, models, tests) -> pd.DataFrame:
    """`tests(y, forecast)` (error_tests or variance_error_tests) applied to
    the forecasts of every model of the comparison, one row per model."""
    return pd.DataFrame([{"model": m, **tests(cv_df["y"], cv_df[m])} for m in models])


# --- input tests of the estimation task -----------------------------------------

UNIT_ROOT_TESTS = ("ADF", "PhillipsPerron", "DFGLS", "ZivotAndrews", "KPSS")
"""The unit-root tests of arch run on each series (null: unit root, except
KPSS: stationarity; Zivot-Andrews allows one break in the level and trend)."""


def unit_root_pvalues(y) -> dict[str, float]:
    """p-value of each test of UNIT_ROOT_TESTS (arch.unitroot, lags by AIC);
    nan for a test that the series is too short to run (arch refuses it)."""
    import arch.unitroot as ur
    from arch.utility.exceptions import InfeasibleTestException

    y = np.asarray(y, dtype=float)
    out = {}
    for name in UNIT_ROOT_TESTS:
        try:
            out[name] = float(getattr(ur, name)(y).pvalue)
        except InfeasibleTestException:  # too few observations for this test
            out[name] = float("nan")
    return out


BREAK_TRIMMING = 0.15
"""Smallest share of the sample between two breaks (Bai and Perron, 2003)."""

MAX_BREAKS = 5
"""Most breaks searched (Bai and Perron's usual maximum)."""


def structural_breaks(y, regressors=None) -> list[int]:
    """Positions of the breaks in the coefficients of y = X b + e (X: the
    constant and the regressors), Bai-Perron's global minimum of the sum of
    squared residuals by dynamic programming (ruptures Dynp, linear cost),
    the number of breaks chosen by BIC up to MAX_BREAKS, at least
    BREAK_TRIMMING of the sample between two breaks. Bai and Perron's sup-F
    tests have no maintained Python implementation: the number is chosen by
    the information criterion, one of their two methods."""
    import ruptures as rpt

    y = np.asarray(y, dtype=float)
    n = len(y)
    X = np.ones((n, 1))
    if regressors is not None:
        X = np.column_stack([X, np.asarray(regressors, dtype=float)])
    k = X.shape[1]
    min_size = max(int(BREAK_TRIMMING * n), k + 1)
    max_breaks = min(MAX_BREAKS, n // min_size - 1)
    if max_breaks < 1:
        return []
    algo = rpt.Dynp(model="linear", min_size=min_size, jump=1).fit(
        np.column_stack([y, X])
    )

    def bic(bkps: list[int]) -> float:
        ssr = algo.cost.sum_of_costs(bkps)
        m = len(bkps) - 1
        return n * np.log(ssr / n) + ((m + 1) * k + m) * np.log(n)

    best = [n]
    for m in range(1, max_breaks + 1):
        bkps = algo.predict(n_bkps=m)
        if bic(bkps) < bic(best):
            best = bkps
    return best[:-1]


def vif(regressors, names) -> dict[str, float]:
    """Variance inflation factor of each regressor (statsmodels, with a
    constant): above 10, the usual threshold, its coefficient is imprecise
    because the other regressors almost explain it."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X = np.column_stack([np.ones(len(regressors)), np.asarray(regressors, float)])
    return {
        name: float(variance_inflation_factor(X, j + 1)) for j, name in enumerate(names)
    }


def johansen_ranks(Y, det_order: int = 0) -> dict[str, int]:
    """Cointegration rank of the series side by side at 5%, by Johansen's trace
    and maximum eigenvalue tests (statsmodels coint_johansen; constant term:
    det_order 0), with the lags in differences chosen by AIC up to Schwert's
    maximum lag (statsmodels select_order, as the VECM model does)."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen, select_order

    from ..models.econometrics import schwert_lags

    Y = np.asarray(Y, dtype=float)
    lags = select_order(Y, maxlags=schwert_lags(len(Y)), deterministic="ci").aic
    res = coint_johansen(Y, det_order, max(int(lags), 1))
    column = 1  # critical values at 90%, 95%, 99%

    def rank(stats_, crit):
        r = 0
        while r < len(stats_) and stats_[r] > crit[r, column]:
            r += 1
        return r

    return {
        "trace": rank(res.lr1, res.cvt),
        "max_eigenvalue": rank(res.lr2, res.cvm),
    }
