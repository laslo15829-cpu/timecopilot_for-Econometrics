from foundationforecast.models.timesfm import TimesFM as _TimesFM

from ..utils.forecaster import Forecaster


class TimesFM(_TimesFM, Forecaster):
    supported_targets = frozenset({"mean"})


__all__ = ["TimesFM"]
