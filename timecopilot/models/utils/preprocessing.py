"""Transformations of y that a model learns in each fit and that are undone
on its forecasts.

A wrapper learns its transformation on the data that `forecast` receives and
on nothing else. In a cross-validation each window calls `forecast` on its
own training part, so the transformation of a window never sees the values
it is judged on: there is no leakage, by construction.
"""

import copy

import numpy as np
import pandas as pd
from coreforecast.grouped_array import GroupedArray
from coreforecast.scalers import LocalBoxCoxScaler

from .forecaster import Forecaster, get_seasonality


def _grouped(values: np.ndarray, sizes: np.ndarray) -> GroupedArray:
    """coreforecast's layout: the series one after the other, and the
    offsets where each one starts."""
    indptr = np.append(0, np.cumsum(sizes)).astype(np.int32)
    return GroupedArray(np.asarray(values, dtype=np.float64), indptr)


class BoxCox(Forecaster):
    """A model of the level fitted on the Box-Cox transform of y.

    In each fit, the lambda of each series is chosen by Guerrero's method
    (coreforecast LocalBoxCoxScaler, as forecast::BoxCox.lambda in R), on the
    data of that fit only. The model forecasts the transformed series; the
    point forecast, the interval bounds and the quantiles are transformed
    back. The transform is monotone, so the bounds and quantiles stay bounds
    and quantiles; the point forecast becomes the median, not the mean, of
    the forecast law (Hyndman and Athanasopoulos, Forecasting: Principles and
    Practice, section 5.6), which is what an absolute error such as the MASE
    rewards.
    """

    supported_targets = frozenset({"mean"})
    requires_positive = True
    preprocessing = (
        "Box-Cox transform of y (Guerrero's lambda, coreforecast), learned in "
        "each fit; the forecasts, bounds and quantiles are transformed back"
    )

    def __init__(self, model: Forecaster, alias: str | None = None):
        if model.multivariate:
            raise ValueError("BoxCox wraps a model of one series at a time.")
        self.model = model
        self.alias = alias or f"{model.alias}BoxCox"
        # the wrapper behaves as the model it wraps
        self.optional = model.optional
        self.exogenous = model.exogenous
        self.selects_specification = model.selects_specification

    @staticmethod
    def _season(freq: str) -> int:
        """Season length of Guerrero's method: at least 2, as in R's
        forecast::BoxCox.lambda (with 1, every subseries is one value)."""
        return max(2, get_seasonality(freq))

    def _transform(self, df: pd.DataFrame, freq: str):
        """The scaler fitted on y, series by series, and df with y
        transformed. Raises ValueError on a value that is not positive."""
        if (df["y"] <= 0).any():
            raise ValueError(f"{self.alias}: Box-Cox needs positive values of y.")
        sizes = df.groupby("unique_id", sort=False).size().to_numpy()
        scaler = LocalBoxCoxScaler(method="guerrero", season_length=self._season(freq))
        z = scaler.fit_transform(_grouped(df["y"].to_numpy(), sizes))
        ids = df["unique_id"].unique()
        self.lambdas_ = dict(zip(ids, scaler.stats_[:, 0].tolist(), strict=True))
        return scaler, df.assign(y=z)

    def fixed_specification(self, y, freq, X=None) -> "Forecaster":
        """The wrapped model chooses its specification on the transformed
        history; the wrapper keeps learning lambda in each fit."""
        if not self.model.selects_specification:
            return self
        one = pd.DataFrame({"unique_id": 0, "y": np.asarray(y, dtype=float)})
        _, z = self._transform(one, freq)
        fixed = self.model.fixed_specification(z["y"].to_numpy(), freq, X)
        return BoxCox(fixed, alias=self.alias)

    def for_cross_validation(self) -> "Forecaster":
        wrapper = copy.copy(self)
        wrapper.model = self.model.for_cross_validation()
        return wrapper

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
        scaler, z = self._transform(df, freq)
        kwargs = {}
        if self.model.exogenous:
            kwargs = {"X_df": X_df, "futr_exog_list": futr_exog_list}
        fcst = self.model.forecast(
            z, h, freq=freq, level=level, quantiles=quantiles, **kwargs
        )
        # back to the scale of y, in the order of the series of the fit
        order = {uid: i for i, uid in enumerate(df["unique_id"].unique())}
        rank = fcst["unique_id"].map(order)
        fcst = fcst.assign(_rank=rank).sort_values(["_rank", "ds"], kind="stable")
        fcst = fcst.drop(columns="_rank").reset_index(drop=True)
        sizes = fcst.groupby("unique_id", sort=False).size().to_numpy()
        name = self.model.alias
        cols = [c for c in fcst.columns if c == name or c.startswith(f"{name}-")]
        for c in cols:
            fcst[c] = scaler.inverse_transform(_grouped(fcst[c].to_numpy(), sizes))
        return fcst.rename(columns={c: self.alias + c[len(name) :] for c in cols})

    def inference_text(self) -> str:
        """The lambdas of the last fit, then what the wrapped model says."""
        lambdas = getattr(self, "lambdas_", {})
        if not lambdas:
            return ""
        head = ", ".join(f"{uid}: {lam:.3f}" for uid, lam in lambdas.items())
        inner = self.model.inference_text()
        text = (
            f"{self.alias}: Box-Cox lambda (Guerrero) {head}; the model below "
            "is fitted on the transformed series."
        )
        return "\n".join(filter(None, [text, inner]))


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values of y filled from the data given and nothing else, per
    series: linear interpolation in time between two observed values
    (pandas `interpolate(method="time")`), the last observed value carried
    forward after the last observation (nothing later is known at the end of
    a fit), and the missing values before the first observation dropped."""
    out = []
    for _, s in df.groupby("unique_id", sort=False):
        y = s.set_index("ds")["y"].interpolate(method="time", limit_area="inside")
        y = y.ffill().to_numpy()
        out.append(s.assign(y=y).dropna(subset=["y"]))
    return pd.concat(out, ignore_index=True)


class Interpolated(Forecaster):
    """A model of one series at a time fitted on y with its missing values
    filled by `fill_missing`, on the data of each fit only: in a
    cross-validation, a value missing just before the cutoff is carried
    forward, never interpolated with a value of the window it is judged on.
    The alias stays the model's: this is how the model runs on a series with
    missing values, not another model."""

    supported_targets = frozenset({"mean"})
    preprocessing = (
        "missing values of y filled in each fit from the data of that fit only "
        "(linear interpolation in time between two observed values, the last "
        "observed value carried forward at the end)"
    )

    def __init__(self, model: Forecaster):
        if model.multivariate:
            raise ValueError("Interpolated wraps a model of one series at a time.")
        self.model = model
        self.alias = model.alias
        self.optional = model.optional
        self.exogenous = model.exogenous
        self.selects_specification = model.selects_specification

    def fixed_specification(self, y, freq, X=None) -> "Forecaster":
        """The specification is chosen on the history, already filled."""
        if not self.model.selects_specification:
            return self
        return Interpolated(self.model.fixed_specification(y, freq, X))

    def for_cross_validation(self) -> "Forecaster":
        wrapper = copy.copy(self)
        wrapper.model = self.model.for_cross_validation()
        return wrapper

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
        kwargs = {}
        if self.model.exogenous:
            kwargs = {"X_df": X_df, "futr_exog_list": futr_exog_list}
        return self.model.forecast(
            fill_missing(df), h, freq=freq, level=level, quantiles=quantiles, **kwargs
        )

    def inference_text(self) -> str:
        return self.model.inference_text()
