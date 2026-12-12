from foundationforecast.models.chronos import Chronos as _Chronos
from foundationforecast.models.chronos import ChronosFinetuningConfig

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class Chronos(_Chronos, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class ChronosVol(LogVarianceForecaster):
    """Chronos on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "ChronosVol", context: int = 1024, **kwargs):
        super().__init__(Chronos(**kwargs), alias, context)


__all__ = ["Chronos", "ChronosVol", "ChronosFinetuningConfig"]
