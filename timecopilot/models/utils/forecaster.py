import copy
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import pandas as pd
from foundationforecast.core.exog.covariates import normalize_exog_strategy
from foundationforecast.core.forecaster import Forecaster as _Forecaster
from foundationforecast.core.forecaster import (
    QuantileConverter,
    _DataProcessor,
    get_seasonality,
    maybe_convert_col_to_datetime,
    maybe_infer_freq,
)

from .design import Design

__all__ = [
    "Forecaster",
    "INFERENCE_COLUMNS",
    "inference_table",
    "QuantileConverter",
    "Residuals",
    "SearchOnce",
    "VolatilityFit",
    "VolatilityForecaster",
    "LogVarianceForecaster",
    "_DataProcessor",
    "get_seasonality",
    "log_squares",
    "maybe_convert_col_to_datetime",
    "maybe_infer_freq",
]


INFERENCE_COLUMNS = [
    "unique_id",
    "term",
    "estimate",
    "std_error",
    "pvalue",
    "kind",
]
"""Columns of `Forecaster.estimate`. kind: "coefficient" (with standard
error and p-value), "statistic" (fit statistics: no standard error),
"importance" (permutation importance of a machine learning model: no
standard error, no p-value), "diagnostic" (a test: the statistic or the
coefficient it is about, and its p-value), "marginal" (a marginal effect
with its standard error and p-value) or "cate" (the effect of the treatment
at given values of the moderators, with its standard error and p-value)."""


def inference_table(fits: dict, statistics: dict | None = None) -> pd.DataFrame:
    """The table of `Forecaster.estimate` from fits that hold `params`,
    `std_errors` and `pvalues` (EconometricFit, MultivariateFit,
    VolatilityFit), plus fit statistics per key ({key: {name: value}})."""
    rows = []
    for uid, fit in fits.items():
        for term, value in fit.params.items():
            rows.append(
                (
                    uid,
                    term,
                    float(value),
                    fit.std_errors.get(term, float("nan")),
                    fit.pvalues.get(term, float("nan")),
                    "coefficient",
                )
            )
        for term, value in (statistics or {}).get(uid, {}).items():
            rows.append((uid, term, float(value), np.nan, np.nan, "statistic"))
    return pd.DataFrame(rows, columns=INFERENCE_COLUMNS)


@dataclass
class Residuals:
    """The in-sample residuals of an estimated model, for the residual tests
    of the evaluation layer (measures.residual_tests)."""

    values: np.ndarray
    """One column per equation (one for a univariate model)."""
    names: tuple[str, ...] = ()
    """Name of each equation of a multivariate model (empty: univariate)."""
    regressors: np.ndarray | None = None
    """The regressors with the constant, same rows (None: no regressor), for
    the tests of heteroskedasticity against them."""
    standardized: bool = False
    """True for the residuals divided by their conditional standard deviation
    (variance models)."""
    ols: bool = False
    """True when the residuals come from least squares (ARDL, VAR): the
    CUSUM test of parameter stability then applies."""
    n_params: int = 0
    """Parameters estimated per equation (degrees of freedom of CUSUM)."""
    ordered: bool = True
    """False for the stacked residuals of a panel, which have no common time
    order: the tests of autocorrelation and stability are then skipped."""


class Forecaster(_Forecaster):
    """TimeCopilot Forecaster base (extends foundationforecast)."""

    supported_targets: ClassVar[frozenset[str]] = frozenset({"mean"})
    """Forecast targets this model can handle (e.g. `"mean"` for the level of
    the series). Used to pick the models that fit the requested target."""

    selects_specification: bool = False
    """True for the Auto models, which choose a specification (ARIMA order,
    ETS components...) before estimating it: see `fixed_specification`."""

    exogenous: bool = False
    """True for the models that take exogenous regressors (the columns of `df`
    other than unique_id, ds and y, with their future values in `X_df`). Read
    through `supports_native_futr_exog`; a model whose support depends on its
    settings (the checkpoint of a foundation model) overrides that method
    instead."""

    panel: ClassVar[bool] = False
    """True for the models that estimate all the series stacked, each
    unique_id being a unit (panel estimators)."""

    forecasts: ClassVar[bool] = True
    """False for the estimators that do not forecast (panels, IV, DML): they
    only run in `estimate`, and the forecast comparison leaves them out."""

    optional: bool = False
    """False: always compared, in full, whatever models the LLM names
    (statistical, statsmodels and arch models: fast, and the reference of
    academic and market econometrics). True: compared only when the LLM names
    it, within the agent's time budget (ML, neural and foundation models,
    ensembles)."""

    requires_positive: ClassVar[bool] = False
    """True for the models defined on positive values only (Box-Cox): the
    comparison leaves them out on a series with zeros or negative values."""

    seasonal_only: ClassVar[bool] = False
    """True for the models that need a seasonal series (seasonal adjustment):
    the comparison leaves them out when the season length is 1."""

    preprocessing: ClassVar[str] = ""
    """What the model does to y before it fits, learned in each fit on the data
    of that fit only and undone on the forecasts ("": nothing). Written in the
    report's Preprocessing section when the model is selected."""

    needs_design: ClassVar[bool] = False
    """True for the causal estimators, which need `design` (the treatment, the
    instruments, the cluster) in `estimate`."""

    assumption: ClassVar[str] = ""
    """An identifying assumption that the estimates cannot check, written
    under the estimation results (empty: none to state)."""

    multivariate: ClassVar[bool] = False
    """True for the models that forecast the series of a panel jointly (VAR,
    VECM...): they need at least two series observed on the same dates, and
    choose their specification once on all of them."""

    def supports_native_futr_exog(self) -> bool:
        """Whether the model takes exogenous regressors: the `exogenous` tag."""
        return self.exogenous

    def residuals(self) -> dict[str, Residuals]:
        """The residuals of the last `estimate` (or forecast) per series, or
        per group of series for a multivariate model; empty for the models
        without in-sample residuals (machine learning, foundation)."""
        return getattr(self, "residuals_", {})

    def estimate(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        design: Design | None = None,
    ) -> pd.DataFrame | None:
        """Estimation on the whole sample, without forecast evaluation: one
        row per series and term, with the columns of `INFERENCE_COLUMNS`.
        `df` may hold exogenous columns, which the models tagged `exogenous`
        use as contemporaneous regressors. `h` is only used by the models that
        tune themselves on forecasts of h steps (the Auto ML models). None for
        the models that give neither inference nor an importance measure
        (foundation models, models without standard errors). `design` names
        the roles of the columns (treatment, instruments, cluster) for the
        causal estimators (tagged `needs_design`); the others ignore it."""
        return None

    def inference_text(self) -> str:
        """The estimated coefficients with their standard errors and p-values,
        as text, after a forecast ("" for the models that give none)."""
        return ""

    def fixed_specification(
        self, y: np.ndarray, freq: str, X: np.ndarray | None = None
    ) -> "Forecaster":
        """This model with the specification it chooses on `y`, kept fixed:
        afterwards only the coefficients are re-estimated (Box-Jenkins
        identification once, then estimation). `X`: exogenous regressors
        aligned with `y`, for the models that take them. Overridden by the
        Auto models; the others have nothing to choose and return themselves."""
        return self

    def for_cross_validation(self) -> "Forecaster":
        """The model as it runs over the windows of one cross-validation:
        itself, except for the models that search hyperparameters (see
        `SearchOnce`)."""
        return self

    def _ensure_forecaster_state(self) -> None:
        if not hasattr(self, "exog_strategy"):
            self.exog_strategy = normalize_exog_strategy(False)
        if not hasattr(self, "reuse_loaded_model"):
            self.reuse_loaded_model = True

    def cross_validation(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        n_windows: int = 1,
        step_size: int | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
        *,
        futr_exog_list: list[str] | None = None,
    ) -> pd.DataFrame:
        model = self.for_cross_validation()
        model._ensure_forecaster_state()
        return super(Forecaster, model).cross_validation(
            df,
            h,
            freq=freq,
            n_windows=n_windows,
            step_size=step_size,
            level=level,
            quantiles=quantiles,
            futr_exog_list=futr_exog_list,
        )

    @staticmethod
    def _maybe_infer_freq(df: pd.DataFrame, freq: str | None) -> str:
        return maybe_infer_freq(df, freq)


class SearchOnce(Forecaster):
    """Base of the models that search hyperparameters inside `forecast` (the
    Auto models of mlforecast and neuralforecast).

    In a cross-validation, the hyperparameters are searched once, on the data
    before the first window, and kept: in the next windows the model is only
    estimated again. A forecast outside a cross-validation searches them on
    its own data."""

    found_: dict | None = None
    """In a cross-validation, what the first window found (empty before it);
    None outside."""

    def for_cross_validation(self) -> "Forecaster":
        model = copy.copy(self)
        model.found_ = {}
        return model


@dataclass
class VolatilityFit:
    """What a variance model estimated on one series.

    This is the whole contract between the variance models and the evaluation
    layer: the evaluation reads these fields and nothing else.
    """

    params: dict[str, float] = field(default_factory=dict)
    """Estimated parameters, numbers only (empty for the fallback)."""
    dist: str = "normal"
    """Innovation law: "normal", "t", "skewt" or "ged"."""
    persistence: float = float("nan")
    """How long a variance shock lasts (nan when there is no simple formula)."""
    std_errors: dict[str, float] = field(default_factory=dict)
    """Standard error of each estimated parameter (empty when the model gives
    none: parameters set rather than estimated, or no likelihood)."""
    pvalues: dict[str, float] = field(default_factory=dict)
    """Two-sided p-value of each estimated parameter (same keys)."""
    mean_forecast: tuple[float, ...] = ()
    """Forecast conditional mean of the returns at each step of the horizon
    (empty: zero mean, the default of the variance models)."""
    at_bound: tuple[str, ...] = ()
    """Parameters estimated on a bound of their space (e.g. alpha = 0): their
    standard errors and p-values are not valid there."""
    fallback: bool = False
    """True when the estimation failed and the forecast is the sample variance
    of the window instead of the model's: the evaluation counts these days
    (see evaluation.variance.one_step_cv) and says so."""


class VolatilityForecaster(Forecaster):
    """Base for the models that forecast the conditional variance of returns.

    `df["y"]` must already hold returns (preferably in percent). Subclasses
    implement `_forecast_variance(y, h)`, the estimation and forecast for one
    series, and set `self._last_fit` there. They may override
    `one_step_variance` when they have nothing to re-estimate (EWMA). This
    class handles everything
    they share: the target tag, the loop over the series, the future dates,
    the fallback and the fits per series (`fits_`).
    """

    supported_targets: ClassVar[frozenset[str]] = frozenset({"variance"})

    _last_std_resid: np.ndarray | None = None
    """Standardized residuals of the last estimation (arch models), set next
    to `_last_fit` by `_forecast_variance`."""

    def _forecast_variance(self, y: np.ndarray, h: int) -> np.ndarray:
        """Return the `h` forecast variances of one series of returns `y`,
        and set `self._last_fit`."""
        raise NotImplementedError

    def one_step_variance(
        self, y: np.ndarray, n_test: int
    ) -> tuple[np.ndarray, list[VolatilityFit]]:
        """One-day-ahead variance forecasts of the last `n_test` returns of `y`.

        Rolling scheme: for each test day, the model is re-estimated on the
        `len(y) - n_test` returns just before it, then forecasts one day ahead.
        A failed estimation falls back, for that day, to the sample variance
        of the window and an empty fit, as in `forecast`.

        Returns:
            The `n_test` forecasts, and the fit used for each of them.
        """
        y = np.asarray(y, dtype=float)
        window = len(y) - n_test
        out, fits = np.empty(n_test), []
        for i in range(n_test):
            sample = y[i : window + i]
            try:
                out[i] = float(self._forecast_variance(sample, 1)[0])
                if not np.isfinite(out[i]):
                    raise RuntimeError("invalid variance forecast")
                fits.append(self._last_fit)
            except Exception:
                out[i] = np.var(sample, ddof=1)
                fits.append(VolatilityFit(fallback=True))
        return out, fits

    @property
    def fitted_params_(self) -> dict:
        """Estimated parameters per series (see `fits_` for the full fits)."""
        return {uid: fit.params for uid, fit in self.fits_.items()}

    def estimate(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        design: Design | None = None,
    ) -> pd.DataFrame | None:
        """The parameters estimated on all the returns of each series, with
        their standard errors and p-values, and the persistence (None when the
        model gives no standard errors: parameters set, not estimated)."""
        self.forecast(df[["unique_id", "ds", "y"]], h=1, freq=freq)
        fits = {uid: fit for uid, fit in self.fits_.items() if fit.std_errors}
        if not fits:
            return None
        persistence = {
            uid: {"persistence": fit.persistence}
            for uid, fit in fits.items()
            if np.isfinite(fit.persistence)
        }
        return inference_table(fits, persistence)

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Forecast the conditional variance of the returns of each series.

        Args:
            df (pd.DataFrame): Columns "unique_id", "ds" and "y" (returns).
            h (int): Forecast horizon.
            freq (str, optional): Frequency of the data. Inferred if None.
            level (list[int | float], optional): Not supported: must be None.
            quantiles (list[float], optional): Not supported: must be None.

        Returns:
            pd.DataFrame: Columns "unique_id", "ds" and the alias column, which
                holds the forecast variance of the returns.
        """
        if level is not None or quantiles is not None:
            raise ValueError(
                f"{self.alias} forecasts a variance: level and quantiles "
                "are not supported."
            )
        inferred_freq = self._maybe_infer_freq(df, freq)
        offset = pd.tseries.frequencies.to_offset(inferred_freq)
        df = maybe_convert_col_to_datetime(df, "ds").sort_values(["unique_id", "ds"])
        out = []
        self.fits_: dict = {}
        self.residuals_: dict[str, Residuals] = {}
        for uid, series in df.groupby("unique_id", sort=False):
            y = series["y"].to_numpy(dtype=float)
            self._last_std_resid = None
            try:
                variance = np.asarray(self._forecast_variance(y, h), dtype=float)
                if variance.shape != (h,) or not np.all(np.isfinite(variance)):
                    raise RuntimeError("invalid variance forecast")
                fit = self._last_fit
                if self._last_std_resid is not None:
                    self.residuals_[uid] = Residuals(
                        values=self._last_std_resid[:, None], standardized=True
                    )
            except Exception:
                # Fallback: the sample variance of the returns, flat over h.
                variance = np.full(h, np.var(y, ddof=1))
                fit = VolatilityFit(fallback=True)
            self.fits_[uid] = fit
            last_ds = pd.Timestamp(series["ds"].iloc[-1])
            out.append(
                pd.DataFrame(
                    {
                        "unique_id": uid,
                        "ds": pd.date_range(last_ds, periods=h + 1, freq=offset)[1:],
                        self.alias: variance,
                    }
                )
            )
        return pd.concat(out, ignore_index=True)


LOG_SQUARES_OFFSET: float = 1e-4
"""Share of var(y) added to y**2 before the log (Fuller, 1996)."""


def log_squares(
    y: np.ndarray, offset: float = LOG_SQUARES_OFFSET
) -> tuple[np.ndarray, float]:
    """log(y**2 + eps) and the shift c that maps it back to a variance.

    If y = sigma * z, then log(y**2) = log(sigma**2) + log(z**2). A model of
    log(y**2) therefore forecasts log(sigma**2) up to a constant. c is chosen
    so that exp(mean of log(y**2) + c) is the mean of y**2 over the sample.
    This c is biased upwards when the variance moves (Jensen): it is only the
    fallback of LogVarianceForecaster, which recomputes c by smearing.
    offset * var(y) is added before the log (Fuller, 1996) so that a day with
    a zero return does not give log(0).
    """
    y = np.asarray(y, dtype=float)
    z = np.log(y**2 + offset * np.var(y))
    return z, float(np.log(np.mean(y**2)) - np.mean(z))


class LogVarianceForecaster(VolatilityForecaster):
    """Variance from any level model of TimeCopilot, applied to log(y**2).

    The level model keeps its own "mean" tag; this wrapper carries the
    "variance" tag. No innovation law is estimated (the VaR uses the normal
    law) and the persistence is n/a. The dates given to the level model are
    one per day, so calendar features have no meaning here.
    """

    supported_targets = frozenset({"variance"})
    optional = True

    batch_one_step: ClassVar[bool] = True
    """True when the level model learns nothing across series (zero-shot
    foundation models, local statistical models): the one-day-ahead forecasts
    of all test days then run in one call. Global models (ML, neural) learn
    across series, so a batch would let early days see later data: they set
    False and are re-estimated day by day."""

    calibration_days: ClassVar[int] = 100
    """Days just before the forecast origin on which c is computed."""
    min_window: ClassVar[int] = 100
    """Below this many days of history, c falls back to log_squares."""

    INDEX_START: ClassVar[pd.Timestamp] = pd.Timestamp(0)
    """First date of the synthetic daily index given to the level model. The
    real dates are dropped on purpose: trading days have gaps (weekends,
    holidays) that break the regular frequency most level models need, and
    each test day becomes its own series, so they could not share real dates
    anyway. It starts at the Unix epoch, the zero of pandas timestamps: only
    the order of the values is used."""

    refit_every: int = 20
    """Global models only (`batch_one_step` False): days between two
    re-estimations in the one-day-ahead comparison. The hyperparameters are
    searched once, on the days before the first forecast, then frozen. The
    model is re-estimated with them every `refit_every` days and forecasts
    one day ahead in between (`cross_validation(refit=refit_every)` of
    mlforecast and neuralforecast). An instance can set its own value."""

    def __init__(self, base: Forecaster, alias: str, context: int = 1024):
        """
        Args:
            base (Forecaster): Any level model of TimeCopilot.
            alias (str): Name of the forecast column.
            context (int): Number of past days given to the level model.
        """
        self.base = base
        self.alias = alias
        self.context = context

    @staticmethod
    def _frame(series: list[tuple[str, np.ndarray]]) -> pd.DataFrame:
        """One long frame, with daily dates: the level model never sees gaps."""
        frames = []
        for uid, z in series:
            ds = pd.date_range(
                LogVarianceForecaster.INDEX_START, periods=len(z), freq="D"
            )
            frames.append(pd.DataFrame({"unique_id": uid, "ds": ds, "y": z}))
        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _fit(c: float) -> VolatilityFit:
        return VolatilityFit(params={"c": c}, dist="normal")

    def _daily_model(self, z: np.ndarray) -> Forecaster:
        """Level model run on the window of each day, in one batched call.

        Args:
            z (np.ndarray): log(y**2) of the days before the first forecast
                of the batch; a model that chooses its specification
                (e.g. the order of an ARIMA) chooses it there, once.

        Returns:
            The level model itself by default.
        """
        return self.base

    def _predict(
        self, series: list[np.ndarray], h: int, model: Forecaster | None = None
    ) -> np.ndarray:
        """Forecasts of log(y**2), one row per series, in one call of `model`
        (default: the level model)."""
        model = self.base if model is None else model
        named = [(f"w{k:05d}", z[-self.context :]) for k, z in enumerate(series)]
        fcst = model.forecast(self._frame(named), h=h, freq="D")
        fcst = fcst.sort_values(["unique_id", "ds"])
        return fcst[model.alias].to_numpy().reshape(len(series), h)

    @staticmethod
    def _smearing(y_days: np.ndarray, pred_days: np.ndarray) -> float:
        """c such that exp(forecast + c) is a variance (Duan's smearing).

        Computed on the days just before the forecast, each forecast one day
        ahead from the data before it: c = log mean(y**2 / exp(forecast)).
        Unlike the shift of log_squares, it does not grow with the swings of
        the variance (Jensen), and it uses no day after the forecast origin.
        """
        return float(np.log(np.mean(y_days**2 / np.exp(pred_days))))

    def _forecast_variance(self, y: np.ndarray, h: int) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        n, m = len(y), self.calibration_days
        if n - m < self.min_window:
            z, c = log_squares(y)
            pred = self._predict([z], h)[0]
        else:
            # Every forecast, calibration days included, uses the n - m days
            # before it: the batched one-step forecasts give the same numbers.
            span = n - m
            model = self._daily_model(log_squares(y[:span])[0])
            pred_all = self._predict(
                [log_squares(y[e - span : e])[0] for e in range(n - m, n + 1)],
                h,
                model,
            )
            c = self._smearing(y[n - m :], pred_all[:-1, 0])
            pred = pred_all[-1]
        self._last_fit = self._fit(c)
        return np.exp(pred + c)

    def _refit_forecasts(
        self, df: pd.DataFrame, n_windows: int, input_size: int
    ) -> np.ndarray:
        """One-day-ahead forecasts of the last `n_windows` values of the one
        series in `df`, for a global model: one hyperparameter search on the
        values before them, then a re-estimation every `refit_every` days on
        at most `input_size` values. Implemented by each family of global
        models."""
        raise NotImplementedError

    def _refit_predict(self, y: np.ndarray, n_days: int, span: int) -> np.ndarray:
        """`_refit_forecasts` on log(y**2), for the last `n_days` days of y.

        One series: the offset of log_squares uses only the days before the
        first forecast, so no forecast sees a later value.
        """
        first = len(y) - n_days
        z = np.log(y**2 + LOG_SQUARES_OFFSET * np.var(y[:first]))
        size = min(span, self.context)
        df = self._frame([("s", z[first - size :])])
        return self._refit_forecasts(df, n_days, size)

    def one_step_variance(
        self, y: np.ndarray, n_test: int
    ) -> tuple[np.ndarray, list[VolatilityFit]]:
        """Same rolling scheme as the base class. When `batch_one_step`, in
        one call: each day is a separate series made of the window just before
        it, so the level model sees no future value. Otherwise (global
        models), one hyperparameter search, then a re-estimation every
        `refit_every` days (see `_refit_forecasts`). The forecasts of the
        calibration days before each test day come from the same call."""
        y = np.asarray(y, dtype=float)
        window = len(y) - n_test
        m = (
            self.calibration_days
            if window - self.calibration_days >= self.min_window
            else 0
        )
        days = range(window - m, len(y))
        span = window - m  # length of every window, as in _forecast_variance
        out = np.full(n_test, np.nan)
        fits = [VolatilityFit() for _ in range(n_test)]
        try:
            if self.batch_one_step:
                series = [log_squares(y[j - span : j])[0] for j in days]
                model = self._daily_model(series[0])
                pred = self._predict(series, 1, model)[:, 0]
            else:
                pred = self._refit_predict(y, len(days), span)
            for i in range(n_test):
                j = window + i  # the day forecast, at position m + i in pred
                if m:
                    c = self._smearing(y[j - m : j], pred[i : m + i])
                else:
                    c = log_squares(y[i : window + i])[1]
                out[i] = np.exp(pred[m + i] + c)
                fits[i] = self._fit(c)
        except Exception:
            pass
        for i in np.flatnonzero(~np.isfinite(out)):
            # Same fallback as the base class, for each failed day.
            out[i] = np.var(y[i : window + i], ddof=1)
            fits[i] = VolatilityFit(fallback=True)
        return out, fits
