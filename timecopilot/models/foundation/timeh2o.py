from foundationforecast.models.timeh2o import TimeH2O as _TimeH2O

from ..utils.forecaster import Forecaster


class TimeH2O(_TimeH2O, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


__all__ = ["TimeH2O"]
