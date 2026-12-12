from foundationforecast.models.toto import Toto as _Toto

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class Toto(_Toto, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class TotoVol(LogVarianceForecaster):
    """Toto on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TotoVol", context: int = 1024, **kwargs):
        super().__init__(Toto(**kwargs), alias, context)


__all__ = ["Toto", "TotoVol"]
