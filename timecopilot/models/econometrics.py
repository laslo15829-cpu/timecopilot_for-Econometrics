"""Econometric models of the level of a series, with exogenous regressors
(statsmodels): SARIMAX, ARDL and the unobserved components model.

Each model chooses its specification once (`fixed_specification`) on the
data it is given first, then only re-estimates its coefficients. It keeps the
estimated parameters, standard errors and p-values of each series in `fits_`.
"""

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .utils.forecaster import Forecaster, QuantileConverter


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


def schwert_lags(n: int) -> int:
    """Schwert's rule for a maximum lag, 12 * (n / 100) ** 0.25 (the default
    of statsmodels' adfuller), at most n / 5."""
    return max(1, min(int(12 * (n / 100) ** 0.25), n // 5))


def _param_names(res) -> list[str]:
    """Names of the estimated parameters of a statsmodels result."""
    names = getattr(res.model, "param_names", None) or res.model.exog_names
    return list(names)


class EconometricForecaster(Forecaster):
    """Base of the statsmodels models of the level: the loop over the series,
    the exogenous columns, the intervals and the fits. Subclasses implement
    `_choose(y, X)` (the specification) and `_fit(y, X)` (the results)."""

    supported_targets = frozenset({"mean"})
    selects_specification = True

    def supports_native_futr_exog(self) -> bool:
        return True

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
        from statsmodels.stats.diagnostic import acorr_ljungbox

        freq = self._maybe_infer_freq(df, freq)
        offset = pd.tseries.frequencies.to_offset(freq)
        keys = ["unique_id", "ds"]
        cols = []
        if X_df is not None:
            cols = futr_exog_list or [c for c in X_df.columns if c not in keys]
        qc = QuantileConverter(level=level, quantiles=quantiles)
        out, self.fits_ = [], {}
        for uid, s in df.groupby("unique_id", sort=False):
            y = s["y"].to_numpy(dtype=float)
            X = s[cols].to_numpy(dtype=float) if cols else None
            X_future = (
                X_df.loc[X_df["unique_id"] == uid, cols].to_numpy(dtype=float)
                if cols
                else None
            )
            model = self
            if getattr(self, "specification", None) is None:
                model = self.fixed_specification(y, freq, X)
            res = model._fit(y, X)
            mean, se = model._predict(res, h, X_future)
            names = _param_names(res)
            self.fits_[uid] = EconometricFit(
                specification=model.specification,
                params=dict(zip(names, map(float, res.params), strict=True)),
                std_errors=dict(zip(names, map(float, res.bse), strict=True)),
                pvalues=dict(zip(names, map(float, res.pvalues), strict=True)),
                ljungbox_pvalue=float(
                    acorr_ljungbox(
                        np.asarray(res.resid)[~np.isnan(res.resid)],
                        lags=[schwert_lags(len(y))],
                    )["lb_pvalue"].iloc[0]
                ),
            )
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

        fit = AutoARIMA(season_length=self.season_length).fit(y, X)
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

        return _SARIMAX(y, exog=X, **self.specification).fit(disp=False)


class ARDL(EconometricForecaster):
    """Autoregressive distributed lag model (statsmodels ARDL): lags of y and
    of each regressor, chosen once by BIC (`ardl_select_order`) up to
    Schwert's maximum lag. Without regressors, an autoregression."""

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

        spec = self.specification
        order = spec["order"] if X is not None else None
        return _ARDL(y, spec["lags"], X, order, trend="c").fit()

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

        return UnobservedComponents(y, exog=X, **self.specification).fit(disp=False)
