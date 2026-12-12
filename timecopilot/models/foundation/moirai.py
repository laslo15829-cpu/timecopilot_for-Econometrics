from foundationforecast.models.moirai import Moirai as _Moirai

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class Moirai(_Moirai, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class MoiraiVol(LogVarianceForecaster):
    """Moirai on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "MoiraiVol", context: int = 1024, **kwargs):
        super().__init__(Moirai(**kwargs), alias, context)


__all__ = ["Moirai", "MoiraiVol"]
