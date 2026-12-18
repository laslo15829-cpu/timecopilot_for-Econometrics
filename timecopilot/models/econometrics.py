"""Econometric models of the level of a series, with exogenous regressors
(statsmodels): SARIMAX, ARDL and the unobserved components model.

Each model chooses its specification once (`fixed_specification`) on the
data it is given first, then only re-estimates its coefficients. It keeps the
estimated parameters, standard errors and p-values of each series in `fits_`.
"""

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .utils.design import Design
from .utils.forecaster import (
    Forecaster,
    QuantileConverter,
    Residuals,
    inference_table,
)


@dataclass
class EconometricFit:
    """What an econometric model estimated on one series."""

    specification: dict = field(default_factory=dict)
    """The chosen orders or lags."""
    params: dict[str, float] = field(default_factory=dict)
    std_errors: dict[str, float] = field(default_factory=dict)
    pvalues: dict[str, float] = field(default_factory=dict)
    ljungbox_pvalue: float = float("nan")
    """Ljung-Box p-value of the residuals (no autocorrelation left)."""
    statistics: dict[str, float] = field(default_factory=dict)
    """Fit statistics of the estimation (nobs, llf, aic, bic, hqic)."""
    robust_pvalues: dict[str, float] = field(default_factory=dict)
    """p-value of each parameter with robust standard errors (sandwich QMLE
    for the likelihood models, Newey-West HAC for least squares)."""
    long_run: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    """Long-run multipliers (estimate, standard error, p-value) of a dynamic
    model, per regressor (ARDL)."""


FIT_STATISTICS = ("nobs", "llf", "aic", "bic", "hqic")
"""Fit statistics read from a statsmodels result, when it has them."""


def _statistics(res) -> dict[str, float]:
    """The fit statistics of a statsmodels result (those it has)."""
    out = {}
    for name in FIT_STATISTICS:
        value = getattr(res, name, None)
        if value is not None and np.isfinite(float(value)):
            out[name] = float(value)
    return out


def _chosen(specification: dict[str, Any] | None) -> dict[str, Any]:
    """The specification of a model, once `fixed_specification` has chosen
    it. RuntimeError before (a model is never estimated without one)."""
    if specification is None:
        raise RuntimeError("The specification has not been chosen yet.")
    return specification


def schwert_lags(n: int) -> int:
    """Schwert's rule for a maximum lag, 12 * (n / 100) ** 0.25 (the default
    of statsmodels' adfuller), at most n / 5."""
    return max(1, min(int(12 * (n / 100) ** 0.25), n // 5))


def var_max_lags(n: int, k: int) -> int:
    """Schwert's maximum lag for a VAR of k series over n periods, capped at
    the largest order statsmodels can estimate, (n - k - 1) // (k + 1) (the
    cap statsmodels' VAR.select_order applies to its own default)."""
    return max(1, min(schwert_lags(n), (n - k - 1) // (k + 1)))


def _residuals(res) -> np.ndarray:
    """The residuals of a statsmodels result without the first
    `loglikelihood_burn` ones: a state-space model (SARIMAX, unobserved
    components, VARMA, dynamic factor) starts from a diffuse state, and its
    first residuals are the levels of the series, not forecast errors."""
    resid = np.asarray(res.resid, dtype=float)
    return resid[getattr(res, "loglikelihood_burn", 0) :]


def _with_constant(X: np.ndarray, n: int) -> np.ndarray:
    """The last `n` rows of the regressors, with a constant in front (the
    residuals of a dynamic model start after its first lags)."""
    X = np.asarray(X, dtype=float)[-n:]
    return np.column_stack([np.ones(len(X)), X])


def _param_names(res, cols: list[str] | None = None) -> list[str]:
    """Names of the estimated parameters of a statsmodels result, with the
    regressors under their column names: statsmodels names them by position
    (x1 in SARIMAX, beta.x1 in UnobservedComponents, both from 1; x0.L0 in
    ARDL, from 0, with the lag)."""
    import re

    names = list(getattr(res.model, "param_names", None) or res.model.exog_names)
    if not cols:
        return names
    out = []
    for name in names:
        if m := re.fullmatch(r"x(\d+)\.L(\d+)", name):
            name = f"{cols[int(m[1])]}.L{m[2]}"
        elif m := re.fullmatch(r"(beta\.)?x(\d+)", name):
            name = f"{m[1] or ''}{cols[int(m[2]) - 1]}"
        out.append(name)
    return out


def newey_west_lags(n: int) -> int:
    """Newey and West's (1994) rule for the lags of HAC standard errors,
    floor(4 * (n / 100) ** (2 / 9))."""
    return max(1, int(4 * (n / 100) ** (2 / 9)))


class EconometricForecaster(Forecaster):
    """Base of the statsmodels models of the level: the loop over the series,
    the exogenous columns, the intervals and the fits. Subclasses implement
    `_choose(y, X)` (the specification) and `_fit(y, X)` (the results)."""

    supported_targets = frozenset({"mean"})
    selects_specification = True
    exogenous = True
    season_length: int | None = None
    specification: dict[str, Any] | None = None
    """The chosen orders or lags; None until `fixed_specification`."""
    fits_: dict[Any, EconometricFit]

    least_squares: bool = False
    """True when the model is estimated by least squares (ARDL): its
    residuals then get the CUSUM test of parameter stability."""

    def _choose(self, y: np.ndarray, X: np.ndarray | None) -> dict:
        raise NotImplementedError

    def _fit(self, y: np.ndarray, X: np.ndarray | None):
        raise NotImplementedError

    def _predict(self, res, h: int, X_future: np.ndarray | None):
        """Forecast mean and standard error over h steps."""
        pred = res.get_forecast(h, exog=X_future)
        return np.asarray(pred.predicted_mean), np.asarray(pred.se_mean)

    def fixed_specification(
        self, y: np.ndarray, freq: str, X: np.ndarray | None = None
    ) -> "EconometricForecaster":
        fixed = copy.copy(self)
        fixed.season_length = self._maybe_get_seasonality(freq)
        fixed.specification = fixed._choose(np.asarray(y, float), X)
        fixed.selects_specification = False
        return fixed

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
        X_df: pd.DataFrame | None = None,
        futr_exog_list: list[str] | None = None,
    ) -> pd.DataFrame:
        freq = self._maybe_infer_freq(df, freq)
        offset = pd.tseries.frequencies.to_offset(freq)
        keys = ["unique_id", "ds"]
        cols = []
        if X_df is not None:
            cols = futr_exog_list or [c for c in X_df.columns if c not in keys]
        qc = QuantileConverter(level=level, quantiles=quantiles)
        out: list[pd.DataFrame] = []
        self.fits_ = {}
        self.residuals_: dict[str, Residuals] = {}
        for uid, s in df.groupby("unique_id", sort=False):
            X_future = (
                X_df.loc[X_df["unique_id"] == uid, cols].to_numpy(dtype=float)
                if X_df is not None and cols
                else None
            )
            model, res = self._fit_series(uid, s, freq, cols)
            mean, se = model._predict(res, h, X_future)
            last = pd.Timestamp(s["ds"].iloc[-1])
            frame = pd.DataFrame(
                {
                    "unique_id": uid,
                    "ds": pd.date_range(last, periods=h + 1, freq=offset)[1:],
                    self.alias: mean,
                }
            )
            for lv in qc.level or []:
                z = stats.norm.ppf(0.5 + lv / 200)
                frame[f"{self.alias}-lo-{lv}"] = mean - z * se
                frame[f"{self.alias}-hi-{lv}"] = mean + z * se
            out.append(frame)
        fcst_df = pd.concat(out, ignore_index=True)
        return qc.maybe_convert_level_to_quantiles(df=fcst_df, models=[self.alias])

    def _fit_series(self, uid, s: pd.DataFrame, freq: str, cols: list[str]):
        """Estimate one series (its specification chosen first when none is
        fixed) and keep its EconometricFit in `fits_`. Returns the model with
        its specification and the statsmodels result."""
        from statsmodels.stats.diagnostic import acorr_ljungbox

        y = s["y"].to_numpy(dtype=float)
        X = s[cols].to_numpy(dtype=float) if cols else None
        model = self
        if getattr(self, "specification", None) is None:
            model = self.fixed_specification(y, freq, X)
        res = model._fit(y, X)
        names = _param_names(res, cols)
        resid = _residuals(res)
        self.fits_[uid] = EconometricFit(
            specification=_chosen(model.specification),
            params=dict(zip(names, map(float, res.params), strict=True)),
            std_errors=dict(zip(names, map(float, res.bse), strict=True)),
            pvalues=dict(zip(names, map(float, res.pvalues), strict=True)),
            ljungbox_pvalue=float(
                acorr_ljungbox(resid[~np.isnan(resid)], lags=[schwert_lags(len(y))])[
                    "lb_pvalue"
                ].iloc[0]
            ),
            statistics=_statistics(res),
        )
        self.residuals_[uid] = Residuals(
            values=resid[:, None],
            regressors=None if X is None else _with_constant(X, len(resid)),
            ols=self.least_squares,
            n_params=len(names),
        )
        return model, res

    def _robust(self, res) -> np.ndarray | None:
        """p-values with robust standard errors: the sandwich (QMLE)
        covariance of a likelihood model, statsmodels' cov_params_robust;
        None when the result has none."""
        from scipy.stats import norm

        cov = getattr(res, "cov_params_robust", None)
        if cov is None:
            return None
        se = np.sqrt(np.diag(np.asarray(cov, dtype=float)))
        return 2 * norm.sf(np.abs(np.asarray(res.params, dtype=float) / se))

    def _long_run(self, res, cols) -> dict[str, tuple[float, float, float]]:
        """Long-run multipliers per regressor; none for a static model."""
        return {}

    def estimate(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        design: Design | None = None,
    ) -> pd.DataFrame:
        """Each series estimated on all its data, its exogenous columns as
        contemporaneous regressors: coefficients with standard errors and
        p-values, fit statistics and the Ljung-Box p-value of the residuals."""
        freq = self._maybe_infer_freq(df, freq)
        cols = [c for c in df.columns if c not in ("unique_id", "ds", "y")]
        self.fits_, self.residuals_ = {}, {}
        for uid, s in df.groupby("unique_id", sort=False):
            model, res = self._fit_series(uid, s, freq, cols)
            # computed here only, not in every refit of a forecast evaluation
            fit = self.fits_[uid]
            robust = model._robust(res)
            if robust is not None:
                fit.robust_pvalues = dict(
                    zip(fit.params, map(float, robust), strict=True)
                )
            fit.long_run = model._long_run(res, cols)
        statistics = {
            uid: {**fit.statistics, "ljungbox_pvalue": fit.ljungbox_pvalue}
            for uid, fit in self.fits_.items()
        }
        table = inference_table(self.fits_, statistics)
        extra = []
        for uid, fit in self.fits_.items():
            extra += [
                (uid, f"long_run.{c}", est, se, p, "coefficient")
                for c, (est, se, p) in fit.long_run.items()
            ]
            extra += [
                (uid, f"{term}: robust", fit.params[term], np.nan, p, "diagnostic")
                for term, p in fit.robust_pvalues.items()
            ]
        if not extra:
            return table
        return pd.concat(
            [table, pd.DataFrame(extra, columns=table.columns)], ignore_index=True
        )

    def inference_text(self) -> str:
        """Specification, coefficients with standard errors and p-values, and
        the Ljung-Box test of the residuals, per series (from `fits_`)."""
        lines = []
        for uid, fit in getattr(self, "fits_", {}).items():
            coefs = ", ".join(
                f"{k}={v:.4g} (s.e. {fit.std_errors[k]:.3g}, p={fit.pvalues[k]:.3f})"
                for k, v in fit.params.items()
            )
            lines.append(
                f"{uid}: {self.alias} {fit.specification}; {coefs}; residual "
                f"Ljung-Box p={fit.ljungbox_pvalue:.3f}"
            )
        return "\n".join(lines)


class SARIMAX(EconometricForecaster):
    """Regression with seasonal ARIMA errors (statsmodels SARIMAX). The order
    is chosen once by AutoARIMA (Hyndman-Khandakar, statsforecast) on the
    first data, with the regressors; statsmodels then estimates the
    coefficients by maximum likelihood and gives their inference."""

    def __init__(self, alias: str = "SARIMAX", season_length: int | None = None):
        self.alias = alias
        self.season_length = season_length
        self.specification = None

    def _choose(self, y, X):
        from statsforecast.models import AutoARIMA

        m = self.season_length if self.season_length is not None else 1
        fit = AutoARIMA(season_length=m).fit(y, X)
        p, q, P, Q, s, d, D = fit.model_["arma"]
        coef = fit.model_["coef"]
        trend = "c" if "intercept" in coef else "t" if "drift" in coef else "n"
        return {
            "order": (p, d, q),
            "seasonal_order": (P, D, Q, s if P or D or Q else 0),
            "trend": trend,
        }

    def _fit(self, y, X):
        from statsmodels.tsa.statespace.sarimax import SARIMAX as _SARIMAX

        return _SARIMAX(y, exog=X, **_chosen(self.specification)).fit(disp=False)


class ARDL(EconometricForecaster):
    """Autoregressive distributed lag model (statsmodels ARDL): lags of y and
    of each regressor, chosen once by BIC (`ardl_select_order`) up to
    Schwert's maximum lag. Without regressors, an autoregression."""

    least_squares = True

    def __init__(self, alias: str = "ARDL", season_length: int | None = None):
        self.alias = alias
        self.season_length = season_length
        self.specification = None

    def _choose(self, y, X):
        from statsmodels.tsa.ar_model import ar_select_order
        from statsmodels.tsa.ardl import ardl_select_order

        maxlag = schwert_lags(len(y))
        if X is None:
            # Without regressors ARDL is an autoregression; statsmodels'
            # ardl_select_order needs at least one regressor.
            sel = ar_select_order(y, maxlag, ic="bic", trend="c")
            return {"lags": max(sel.ar_lags or [0]), "order": None}
        sel = ardl_select_order(y, maxlag, X, maxlag, ic="bic", trend="c")
        lags, *orders = sel.model.ardl_order
        return {"lags": lags, "order": dict(enumerate(orders))}

    def _fit(self, y, X):
        from statsmodels.tsa.ardl import ARDL as _ARDL

        spec = _chosen(self.specification)
        order = spec["order"] if X is not None else None
        return _ARDL(y, spec["lags"], X, order, trend="c").fit()

    def _robust(self, res):
        """Newey-West (HAC) p-values (Newey and West's lag rule)."""
        n = int(res.nobs)
        hac = res.model.fit(cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(n)})
        return np.asarray(hac.pvalues, dtype=float)

    def _long_run(self, res, cols):
        """Long-run multiplier of each regressor, -theta_x / theta_y of the
        cointegrating vector of the error-correction form (statsmodels
        UECM.from_ardl, which gives the delta-method standard errors)."""
        import re

        from statsmodels.tsa.ardl import UECM

        _, *orders = res.model.ardl_order
        # statsmodels' UECM needs every regressor lagged at least once
        if not cols or not res.model.ardl_order[0] or min(orders, default=0) < 1:
            return {}
        uecm = UECM.from_ardl(res.model).fit()
        params = np.asarray(uecm.ci_params, dtype=float)
        bse = np.asarray(uecm.ci_bse, dtype=float)
        pvalues = np.asarray(uecm.ci_pvalues, dtype=float)
        # the cointegrating vector follows the first columns of the UECM
        # (constant, y.L1, then x0.L1, x1.L1, ...), normalised on y.L1
        names = uecm.model.exog_names[: len(params)]
        out = {}
        for j, name in enumerate(names):
            if m := re.fullmatch(r"x(\d+)\.L1", name):
                out[cols[int(m[1])]] = (-params[j], bse[j], pvalues[j])
        return out

    def _predict(self, res, h, X_future):
        n = res.model.data.orig_endog.shape[0]
        pred = res.get_prediction(start=n, end=n + h - 1, exog_oos=X_future)
        return np.asarray(pred.predicted_mean), np.asarray(pred.se_mean)


class UnobservedComponentsX(EconometricForecaster):
    """Basic structural model (Harvey): local linear trend, a stochastic
    seasonal of the season length when there is one, and the regressors
    (statsmodels UnobservedComponents). The specification is set; there is
    nothing to choose."""

    def __init__(self, alias: str = "UnobservedComponentsX", season_length=None):
        self.alias = alias
        self.season_length = season_length
        self.specification = None

    def _choose(self, y, X):
        m = self.season_length
        return {"level": "local linear trend", "seasonal": m if m and m > 1 else None}

    def _fit(self, y, X):
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        return UnobservedComponents(y, exog=X, **_chosen(self.specification)).fit(
            disp=False
        )


# --- Multivariate models ----------------------------------------------------


@dataclass
class MultivariateFit:
    """What a multivariate model estimated on the series of a panel jointly."""

    specification: dict = field(default_factory=dict)
    """The chosen orders, lags or cointegration rank."""
    params: dict[str, float] = field(default_factory=dict)
    """Coefficients, named "equation: parameter"."""
    std_errors: dict[str, float] = field(default_factory=dict)
    pvalues: dict[str, float] = field(default_factory=dict)
    whiteness_pvalue: float = float("nan")
    """Portmanteau test of the residuals (no autocorrelation left in any
    equation), statsmodels test_whiteness or Ljung-Box per equation for the
    state-space models (smallest p-value)."""
    tests: dict[str, str] = field(default_factory=dict)
    """Other tests of the model, as written (stability, Johansen)."""
    statistics: dict[str, float] = field(default_factory=dict)
    """Fit statistics of the estimation (nobs, llf, aic, bic, hqic)."""


def _wide(
    df: pd.DataFrame, cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The series of a panel side by side (one column per unique_id), and its
    exogenous columns side by side (one column per variable when every series
    has the same values, one per variable and series otherwise)."""
    ds = df.groupby("unique_id")["ds"].apply(lambda s: tuple(s))
    if len(ds) < 2 or ds.nunique() != 1:
        raise ValueError(
            "A multivariate model needs at least two series observed on the same dates."
        )
    Y = df.pivot(index="ds", columns="unique_id", values="y")
    Y.columns = [str(c) for c in Y.columns]
    if not cols:
        return Y, None
    X = {}
    for c in cols:
        per = df.pivot(index="ds", columns="unique_id", values=c)
        if all(np.allclose(per.iloc[:, 0], per[k]) for k in per.columns):
            X[c] = per.iloc[:, 0]
        else:
            for k in per.columns:
                X[f"{c}[{k}]"] = per[k]
    return Y, pd.DataFrame(X)


def _future_wide(X_df: pd.DataFrame, cols: list[str], X: pd.DataFrame) -> np.ndarray:
    """The future exogenous values in the layout of `_wide`."""
    out = {}
    for name in X.columns:
        if name in cols:
            out[name] = X_df.groupby("ds", sort=True)[name].first()
        else:
            c, k = name[:-1].split("[", 1)
            out[name] = X_df[X_df["unique_id"].astype(str) == k].set_index("ds")[c]
    return pd.DataFrame(out).sort_index().to_numpy(dtype=float)


def _flatten(table: pd.DataFrame) -> dict[str, float]:
    """A statsmodels table of coefficients (rows: parameters, columns:
    equations) as {"equation: parameter": value}."""
    return {
        f"{eq}: {name}": float(table.loc[name, eq])
        for eq in table.columns
        for name in table.index
    }


class MultivariateForecaster(Forecaster):
    """Base of the models that forecast the series of a panel jointly
    (`multivariate`): the series side by side, the exogenous columns, the
    intervals and the fit. Subclasses implement `_choose(Y, X)` and
    `_fit(Y, X)` (Y, X: DataFrames, one column per series or regressor), and
    `_predict(res, h, X_future)` -> mean and standard error, (h, k) each."""

    supported_targets = frozenset({"mean"})
    selects_specification = True
    multivariate = True
    exogenous = True
    specification: dict[str, Any] | None = None
    """The chosen orders, lags or rank; None until `fixed_specification`."""
    fits_: dict[str, MultivariateFit]

    least_squares: bool = False
    """True when the equations are estimated by least squares (VAR):
    their residuals then get the CUSUM test of parameter stability."""

    def _choose(self, Y: pd.DataFrame, X: pd.DataFrame | None) -> dict:
        raise NotImplementedError

    def _fit(self, Y: pd.DataFrame, X: pd.DataFrame | None):
        raise NotImplementedError

    def _predict(self, res, h: int, X_future: np.ndarray | None):
        raise NotImplementedError

    def _describe(self, res, Y: pd.DataFrame) -> MultivariateFit:
        raise NotImplementedError

    def fixed_specification(
        self, y: pd.DataFrame, freq: str, X: pd.DataFrame | None = None
    ) -> "MultivariateForecaster":
        """The specification chosen once on the series side by side (`y`:
        one column per series)."""
        fixed = copy.copy(self)
        fixed.specification = fixed._choose(y, X)
        fixed.selects_specification = False
        return fixed

    def joint_history(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """The series of `df` and its exogenous columns side by side."""
        cols = [c for c in df.columns if c not in ("unique_id", "ds", "y")]
        return _wide(df, cols)

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
        X_df: pd.DataFrame | None = None,
        futr_exog_list: list[str] | None = None,
    ) -> pd.DataFrame:
        freq = self._maybe_infer_freq(df, freq)
        offset = pd.tseries.frequencies.to_offset(freq)
        keys = ["unique_id", "ds"]
        cols = []
        if X_df is not None:
            cols = futr_exog_list or [c for c in X_df.columns if c not in keys]
        Y, X = _wide(df[[*keys, "y", *cols]], cols)
        X_future = _future_wide(X_df, cols, X) if X is not None else None
        model = self
        if getattr(self, "specification", None) is None:
            model = self.fixed_specification(Y, freq, X)
        res = model._fit(Y, X)
        mean, se = model._predict(res, h, X_future)
        self._keep_fit(model, res, Y)
        dates = pd.date_range(Y.index[-1], periods=h + 1, freq=offset)[1:]
        qc = QuantileConverter(level=level, quantiles=quantiles)
        out = []
        uid_type = type(df["unique_id"].iloc[0])
        for j, uid in enumerate(Y.columns):
            frame = pd.DataFrame(
                {"unique_id": uid_type(uid), "ds": dates, self.alias: mean[:, j]}
            )
            for lv in qc.level or []:
                z = stats.norm.ppf(0.5 + lv / 200)
                frame[f"{self.alias}-lo-{lv}"] = mean[:, j] - z * se[:, j]
                frame[f"{self.alias}-hi-{lv}"] = mean[:, j] + z * se[:, j]
            out.append(frame)
        fcst_df = pd.concat(out, ignore_index=True)
        return qc.maybe_convert_level_to_quantiles(df=fcst_df, models=[self.alias])

    def _keep_fit(self, model, res, Y: pd.DataFrame) -> None:
        """Keep the MultivariateFit of the series side by side in `fits_`."""
        fit = model._describe(res, Y)
        fit.specification = model.specification
        fit.statistics = _statistics(res)
        key = ", ".join(Y.columns)
        self.fits_ = {key: fit}
        resid = _residuals(res)
        if resid.ndim == 2 and resid.shape[1] == Y.shape[1]:
            self.residuals_ = {
                key: Residuals(
                    values=resid,
                    names=tuple(Y.columns),
                    ols=self.least_squares,
                    n_params=len(fit.params) // Y.shape[1],
                )
            }
        else:
            self.residuals_ = {}

    def estimate(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        design: Design | None = None,
    ) -> pd.DataFrame:
        """The series of the panel estimated jointly on all their dates, the
        exogenous columns as contemporaneous regressors: coefficients named
        "equation: parameter" with standard errors and p-values, fit
        statistics and the whiteness test of the residuals. ValueError
        without two series observed on the same dates."""
        cols = [c for c in df.columns if c not in ("unique_id", "ds", "y")]
        Y, X = _wide(df, cols)
        model = self
        if getattr(self, "specification", None) is None:
            model = self.fixed_specification(Y, self._maybe_infer_freq(df, freq), X)
        self._keep_fit(model, model._fit(Y, X), Y)
        statistics = {
            key: {**fit.statistics, "whiteness_pvalue": fit.whiteness_pvalue}
            for key, fit in self.fits_.items()
        }
        return inference_table(self.fits_, statistics)

    def inference_text(self) -> str:
        """Specification, coefficients with standard errors and p-values, and
        the tests of the residuals (from `fits_`)."""
        lines = []
        for uids, fit in getattr(self, "fits_", {}).items():
            coefs = ", ".join(
                f"{k}={v:.4g} (s.e. {fit.std_errors[k]:.3g}, p={fit.pvalues[k]:.3f})"
                for k, v in fit.params.items()
            )
            tests = "; ".join(f"{k}: {v}" for k, v in fit.tests.items())
            lines.append(
                f"{uids} (jointly): {self.alias} {fit.specification}; {coefs}; "
                f"residual whiteness p={fit.whiteness_pvalue:.3f}"
                + (f"; {tests}" if tests else "")
            )
        return "\n".join(lines)


def _var_lags(Y: pd.DataFrame, X: pd.DataFrame | None) -> int:
    """VAR lag order chosen by AIC up to Schwert's maximum lag (at least 1)."""
    from statsmodels.tsa.api import VAR as _VAR

    order = _VAR(Y, exog=X).select_order(maxlags=var_max_lags(len(Y), Y.shape[1]))
    return max(int(order.aic), 1)


class VAR(MultivariateForecaster):
    """Vector autoregression in levels (statsmodels VAR), with the exogenous
    columns as regressors (VARX). The lag order is chosen once by AIC up to
    Schwert's maximum lag. In levels, the VAR forecasts consistently with or
    without unit roots (Sims, Stock and Watson, 1990); VECM models the
    cointegration explicitly."""

    least_squares = True

    def __init__(self, alias: str = "VAR"):
        self.alias = alias
        self.specification = None

    def _choose(self, Y, X):
        return {"lags": _var_lags(Y, X)}

    def _fit(self, Y, X):
        from statsmodels.tsa.api import VAR as _VAR

        return _VAR(Y, exog=X).fit(_chosen(self.specification)["lags"], trend="c")

    def _predict(self, res, h, X_future):
        p = res.k_ar
        mean = res.forecast(res.endog[-p:], h, exog_future=X_future)
        cov = res.forecast_cov(h)
        return mean, np.sqrt(np.diagonal(cov, axis1=1, axis2=2))

    def _describe(self, res, Y):
        white = res.test_whiteness(nlags=max(schwert_lags(len(Y)), res.k_ar + 1))
        return MultivariateFit(
            params=_flatten(res.params),
            std_errors=_flatten(res.bse),
            pvalues=_flatten(res.pvalues),
            whiteness_pvalue=float(white.pvalue),
            tests={"stable": "yes" if res.is_stable() else "no (explosive roots)"},
        )


class VECM(MultivariateForecaster):
    """Vector error correction model (statsmodels VECM): the lag order of the
    differences chosen once by AIC, then the cointegration rank by Johansen's
    trace test at 5% (constant in the data, det_order=0). Rank 0 is a VAR in
    differences; full rank, a stationary VAR."""

    def __init__(self, alias: str = "VECM"):
        self.alias = alias
        self.specification = None

    def _choose(self, Y, X):
        from statsmodels.tsa.vector_ar.vecm import select_coint_rank, select_order

        maxlags = schwert_lags(len(Y))
        k_ar_diff = int(select_order(Y, maxlags, deterministic="co", exog=X).aic)
        rank = select_coint_rank(Y, 0, k_ar_diff, method="trace", signif=0.05)
        return {"k_ar_diff": k_ar_diff, "coint_rank": int(rank.rank)}

    def _fit(self, Y, X):
        from statsmodels.tsa.vector_ar.vecm import VECM as _VECM

        return _VECM(Y, exog=X, deterministic="co", **_chosen(self.specification)).fit()

    def _predict(self, res, h, X_future):
        mean, lo, hi = res.predict(h, alpha=0.05, exog_fc=X_future)
        return mean, (hi - lo) / (2 * stats.norm.ppf(0.975))

    def _describe(self, res, Y):
        from statsmodels.tsa.vector_ar.vecm import select_coint_rank

        names = list(Y.columns)
        k = len(names)
        params, se, pv = {}, {}, {}
        # statsmodels' own names (VECMResults.summary): "ec1" for the loading
        # on the first cointegrating relation, "L1.realcons" for the first lag
        # of the difference of realcons (gamma columns: lag by lag, then the
        # series in order)
        blocks = [
            (
                [f"ec{j + 1}" for j in range(res.alpha.shape[1])],
                res.alpha,
                res.stderr_alpha,
                res.pvalues_alpha,
            )
        ]
        if _chosen(self.specification)["k_ar_diff"]:
            blocks.append(
                (
                    [
                        f"L{j // k + 1}.{names[j % k]}"
                        for j in range(res.gamma.shape[1])
                    ],
                    res.gamma,
                    res.stderr_gamma,
                    res.pvalues_gamma,
                )
            )
        # the constant outside the cointegrating relation (deterministic="co")
        blocks.append(
            (["const"], res.det_coef, res.stderr_det_coef, res.pvalues_det_coef)
        )
        for labels, value, err, p in blocks:
            for i, eq in enumerate(names):
                for j, label in enumerate(labels):
                    key = f"{eq}: {label}"
                    params[key], se[key], pv[key] = (
                        float(value[i, j]),
                        float(err[i, j]),
                        float(p[i, j]),
                    )
        # the cointegrating vectors, normalised on the first r series
        # (statsmodels' "beta.1"...; the normalised entries are left out)
        r = res.beta.shape[1]
        for j in range(r):
            for i, name in enumerate(names[r:], start=r):
                key = f"ec{j + 1}: beta.{name}"
                params[key], se[key], pv[key] = (
                    float(res.beta[i, j]),
                    float(res.stderr_beta[i, j]),
                    float(res.pvalues_beta[i, j]),
                )
        johansen = select_coint_rank(
            Y, 0, _chosen(self.specification)["k_ar_diff"], method="trace", signif=0.05
        )
        trace = ", ".join(
            f"r<={r}: {stat:.2f} (5% c.v. {cv:.2f})"
            for r, (stat, cv) in enumerate(
                zip(johansen.test_stats, johansen.crit_vals, strict=True)
            )
        )
        white = res.test_whiteness(
            nlags=max(
                schwert_lags(len(Y)), _chosen(self.specification)["k_ar_diff"] + 2
            )
        )
        return MultivariateFit(
            params=params,
            std_errors=se,
            pvalues=pv,
            whiteness_pvalue=float(white.pvalue),
            tests={"Johansen trace": trace},
        )


class _StateSpaceMultivariate(MultivariateForecaster):
    """Common part of the statsmodels state-space models of a panel: the
    forecast and its standard errors, the coefficients, and the smallest
    Ljung-Box p-value of the residuals of the equations."""

    def _predict(self, res, h, X_future):
        pred = res.get_forecast(h, exog=X_future)
        return np.asarray(pred.predicted_mean), np.asarray(pred.se_mean)

    def _describe(self, res, Y):
        from statsmodels.stats.diagnostic import acorr_ljungbox

        names = list(res.model.param_names)
        resid = _residuals(res)
        lags = [schwert_lags(len(Y))]
        white = min(
            float(acorr_ljungbox(resid[:, j], lags=lags)["lb_pvalue"].iloc[0])
            for j in range(resid.shape[1])
        )
        return MultivariateFit(
            params=dict(zip(names, map(float, res.params), strict=True)),
            std_errors=dict(zip(names, map(float, res.bse), strict=True)),
            pvalues=dict(zip(names, map(float, res.pvalues), strict=True)),
            whiteness_pvalue=white,
        )


class VARMA(_StateSpaceMultivariate):
    """Vector ARMA(p, 1) by maximum likelihood (statsmodels VARMAX), with the
    exogenous columns as regressors. p is the VAR lag order chosen once by
    AIC. VARMA models are not identified in general and their likelihood is
    slow to maximize (seconds per fit): not compared by default."""

    def __init__(self, alias: str = "VARMA"):
        self.alias = alias
        self.specification = None

    def _choose(self, Y, X):
        return {"order": (_var_lags(Y, X), 1)}

    def _fit(self, Y, X):
        from statsmodels.tsa.statespace.varmax import VARMAX

        return VARMAX(Y, exog=X, trend="c", **_chosen(self.specification)).fit(
            disp=False, maxiter=200
        )


class DynamicFactor(_StateSpaceMultivariate):
    """Dynamic factor model (statsmodels DynamicFactor): one common factor
    following an AR(1), on the series standardized with the mean and
    standard deviation of the data it is fit on (as statsmodels advises);
    forecasts and standard errors are put back on the scale of the series.
    The specification is set; there is nothing to choose."""

    def __init__(self, alias: str = "DynamicFactor"):
        self.alias = alias
        self.specification = None

    def _choose(self, Y, X):
        return {"k_factors": 1, "factor_order": 1}

    def _fit(self, Y, X):
        from statsmodels.tsa.statespace.dynamic_factor import (
            DynamicFactor as _DynamicFactor,
        )

        self._center, self._scale = Y.mean().to_numpy(), Y.std().to_numpy()
        Z = (Y - self._center) / self._scale
        return _DynamicFactor(Z, exog=X, **_chosen(self.specification)).fit(disp=False)

    def _predict(self, res, h, X_future):
        mean, se = super()._predict(res, h, X_future)
        return self._center + self._scale * mean, self._scale * se
