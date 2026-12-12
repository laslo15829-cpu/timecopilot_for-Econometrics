from foundationforecast.models.timegpt import TimeGPT as _TimeGPT
from foundationforecast.models.timegpt import TimeGPTFinetuningConfig

from ..utils.forecaster import Forecaster


class TimeGPT(_TimeGPT, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True
    exogenous = True


__all__ = ["TimeGPT", "TimeGPTFinetuningConfig"]
