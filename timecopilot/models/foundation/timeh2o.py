from foundationforecast.models.timeh2o import TimeH2O as _TimeH2O

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class TimeH2O(_TimeH2O, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class TimeH2OVol(LogVarianceForecaster):
    """TimeH2O on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TimeH2OVol", context: int = 1024, **kwargs):
        super().__init__(TimeH2O(**kwargs), alias, context)


__all__ = ["TimeH2O", "TimeH2OVol"]
