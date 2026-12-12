from foundationforecast.models.sundial import Sundial as _Sundial

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class Sundial(_Sundial, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class SundialVol(LogVarianceForecaster):
    """Sundial on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "SundialVol", context: int = 1024, **kwargs):
        super().__init__(Sundial(**kwargs), alias, context)


__all__ = ["Sundial", "SundialVol"]
