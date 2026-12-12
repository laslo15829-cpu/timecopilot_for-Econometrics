from foundationforecast.models.timesfm import TimesFM as _TimesFM

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class TimesFM(_TimesFM, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True
    exogenous = True


class TimesFMVol(LogVarianceForecaster):
    """TimesFM on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TimesFMVol", context: int = 1024, **kwargs):
        super().__init__(TimesFM(**kwargs), alias, context)


__all__ = ["TimesFM", "TimesFMVol"]
