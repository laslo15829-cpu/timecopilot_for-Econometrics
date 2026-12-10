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
    "_DataProcessor",
    "get_seasonality",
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
    `one_step_variance` with a faster filter. This class handles everything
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
    ) -> tuple[np.ndarray, VolatilityFit]:
        """One-day-ahead variance forecasts of the last `n_test` returns of `y`.

        Default: the model is refitted on y[:t] for each test day t (slow but
        valid for any model). Models with a variance filter override it: they
        estimate once on y[:-n_test] and keep the parameters fixed.

        Returns:
            The `n_test` forecasts, and the fit used for the last one.
        """
        y = np.asarray(y, dtype=float)
        start = len(y) - n_test
        out = np.array(
            [self._forecast_variance(y[:t], 1)[0] for t in range(start, len(y))]
        )
        return out, self._last_fit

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
