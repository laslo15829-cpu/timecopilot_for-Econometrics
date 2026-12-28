from foundationforecast.models.timesfm import TimesFM as _TimesFM

from ..utils.forecaster import Forecaster


class TimesFM(_TimesFM, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True
    exogenous = True


__all__ = ["TimesFM"]
