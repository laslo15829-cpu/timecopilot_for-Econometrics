from foundationforecast.models.timestral import Timestral as _Timestral

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class Timestral(_Timestral, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True
    exogenous = True


class TimestralVol(LogVarianceForecaster):
    """Timestral on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TimestralVol", context: int = 1024, **kwargs):
        super().__init__(Timestral(**kwargs), alias, context)


__all__ = ["Timestral", "TimestralVol"]
