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

__all__ = [
    "Forecaster",
    "QuantileConverter",
    "VolatilityFit",
    "VolatilityForecaster",
    "LogVarianceForecaster",
    "QuantileVarianceForecaster",
    "_DataProcessor",
    "get_seasonality",
    "log_squares",
    "maybe_convert_col_to_datetime",
    "maybe_infer_freq",
]


class Forecaster(_Forecaster):
    """TimeCopilot Forecaster base (extends foundationforecast)."""

    supported_targets: ClassVar[frozenset[str]] = frozenset({"mean"})
    """Forecast targets this model can handle (e.g. `"mean"` for the level of
    the series). Used to pick the models that fit the requested target."""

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
        self._ensure_forecaster_state()
        return super().cross_validation(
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


@dataclass
class VolatilityFit:
    """What a variance model estimated on one series.

    This is the whole contract between the variance models and the evaluation
    layer: the evaluation reads these three fields and nothing else.
    """

    params: dict[str, float] = field(default_factory=dict)
    """Estimated parameters, numbers only (empty for the fallback)."""
    dist: str = "normal"
    """Innovation law: "normal", "t", "skewt" or "ged"."""
    persistence: float = float("nan")
    """How long a variance shock lasts (nan when there is no simple formula)."""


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
                fits.append(VolatilityFit())
        return out, fits

    @property
    def fitted_params_(self) -> dict:
        """Estimated parameters per series (see `fits_` for the full fits)."""
        return {uid: fit.params for uid, fit in self.fits_.items()}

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
        for uid, series in df.groupby("unique_id", sort=False):
            y = series["y"].to_numpy(dtype=float)
            try:
                variance = np.asarray(self._forecast_variance(y, h), dtype=float)
                if variance.shape != (h,) or not np.all(np.isfinite(variance)):
                    raise RuntimeError("invalid variance forecast")
                fit = self._last_fit
            except Exception:
                # Fallback: the sample variance of the returns, flat over h.
                variance = np.full(h, np.var(y, ddof=1))
                fit = VolatilityFit()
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


def log_squares(y: np.ndarray) -> tuple[np.ndarray, float]:
    """log(y**2 + eps) and the shift c that maps it back to a variance.

    If y = sigma * z, then log(y**2) = log(sigma**2) + log(z**2). A model of
    log(y**2) therefore forecasts log(sigma**2) up to a constant. c is chosen
    so that exp(mean of log(y**2) + c) is the mean of y**2 over the sample.
    This c is biased upwards when the variance moves (Jensen): it is only the
    fallback of LogVarianceForecaster, which recomputes c by smearing.
    eps avoids log(0) on days with a zero return.
    """
    y = np.asarray(y, dtype=float)
    z = np.log(y**2 + 1e-4 * np.var(y))
    return z, float(np.log(np.mean(y**2)) - np.mean(z))


class LogVarianceForecaster(VolatilityForecaster):
    """Variance from any level model of TimeCopilot, applied to log(y**2).

    The level model keeps its own "mean" tag; this wrapper carries the
    "variance" tag. No innovation law is estimated (the VaR uses the normal
    law) and the persistence is n/a. The dates given to the level model are
    one per day, so calendar features have no meaning here.
    """

    supported_targets = frozenset({"variance"})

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

    INDEX_START: ClassVar[pd.Timestamp] = pd.Timestamp("2000-01-01")
    """First date of the synthetic daily index given to the level model. The
    real dates are dropped on purpose: trading days have gaps (weekends,
    holidays) that break the regular frequency most level models need, and
    each test day becomes its own series, so they could not share real dates
    anyway. Any date works: only the order of the values is used."""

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

    def _predict(self, series: list[np.ndarray], h: int) -> np.ndarray:
        """Forecasts of log(y**2), one row per series, in one call."""
        named = [(f"w{k:05d}", z[-self.context :]) for k, z in enumerate(series)]
        fcst = self.base.forecast(self._frame(named), h=h, freq="D")
        fcst = fcst.sort_values(["unique_id", "ds"])
        return fcst[self.base.alias].to_numpy().reshape(len(series), h)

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
            pred_all = self._predict(
                [log_squares(y[e - span : e])[0] for e in range(n - m, n + 1)], h
            )
            c = self._smearing(y[n - m :], pred_all[:-1, 0])
            pred = pred_all[-1]
        self._last_fit = self._fit(c)
        return np.exp(pred + c)

    def one_step_variance(
        self, y: np.ndarray, n_test: int
    ) -> tuple[np.ndarray, list[VolatilityFit]]:
        """Same rolling scheme as the base class, in one call when
        `batch_one_step`: each day is a separate series made of the window
        just before it, so the level model sees no future value. The forecasts
        of the calibration days before each test day come from the same call."""
        if not self.batch_one_step:
            return super().one_step_variance(y, n_test)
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
            series = [log_squares(y[j - span : j])[0] for j in days]
            pred = self._predict(series, 1)[:, 0]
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
            fits[i] = VolatilityFit()
        return out, fits


class QuantileVarianceForecaster(VolatilityForecaster):
    """Variance read from the forecast distribution of a probabilistic model
    (Chronos, TimesFM, Moirai, TiRex, Toto...) given the returns themselves.

    sigma = (q75 - q25) / 1.349, the interquartile range of a normal law:
    robust to fat tails. No innovation law is estimated (the VaR uses the
    normal law). An option next to LogVarianceForecaster: the model comparison
    (QLIKE, DM, MCS) tells which works better on the data. Use as
    QuantileVarianceForecaster(Chronos(), alias="ChronosQVol").
    """

    supported_targets = frozenset({"variance"})

    batch_one_step: ClassVar[bool] = True
    """See LogVarianceForecaster.batch_one_step (False for global models)."""

    def __init__(self, base: Forecaster, alias: str, context: int = 1024):
        """
        Args:
            base (Forecaster): A TimeCopilot model that returns quantiles.
            alias (str): Name of the forecast column.
            context (int): Number of past days given to the model.
        """
        self.base = base
        self.alias = alias
        self.context = context

    def _predict(self, series: list[np.ndarray], h: int) -> np.ndarray:
        """Variance forecasts, one row per series, in one call."""
        named = [(f"w{k:05d}", y[-self.context :]) for k, y in enumerate(series)]
        frame = LogVarianceForecaster._frame(named)
        fcst = self.base.forecast(frame, h=h, freq="D", quantiles=[0.25, 0.75])
        fcst = fcst.sort_values(["unique_id", "ds"])
        a = self.base.alias
        iqr = fcst[f"{a}-q-75"].to_numpy() - fcst[f"{a}-q-25"].to_numpy()
        return ((iqr / 1.349) ** 2).reshape(len(series), h)

    def _forecast_variance(self, y: np.ndarray, h: int) -> np.ndarray:
        self._last_fit = VolatilityFit(dist="normal")
        return self._predict([np.asarray(y, dtype=float)], h)[0]

    def one_step_variance(
        self, y: np.ndarray, n_test: int
    ) -> tuple[np.ndarray, list[VolatilityFit]]:
        """Same rolling scheme as the base class, in one call when
        `batch_one_step` (see LogVarianceForecaster.one_step_variance)."""
        if not self.batch_one_step:
            return super().one_step_variance(y, n_test)
        y = np.asarray(y, dtype=float)
        window = len(y) - n_test
        fits = [VolatilityFit(dist="normal") for _ in range(n_test)]
        try:
            series = [y[i : window + i] for i in range(n_test)]
            out = self._predict(series, 1)[:, 0]
        except Exception:
            out = np.full(n_test, np.nan)
        for i in np.flatnonzero(~np.isfinite(out) | (out <= 0)):
            # Same fallback as the base class, for each failed day.
            out[i] = np.var(y[i : window + i], ddof=1)
            fits[i] = VolatilityFit()
        return out, fits
