from foundationforecast.models.tafsut import Tafsut as _Tafsut

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class Tafsut(_Tafsut, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class TafsutVol(LogVarianceForecaster):
    """Tafsut on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TafsutVol", context: int = 1024, **kwargs):
        super().__init__(Tafsut(**kwargs), alias, context)


__all__ = ["Tafsut", "TafsutVol"]
