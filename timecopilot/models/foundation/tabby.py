from foundationforecast.models.tabby import Tabby as _Tabby

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class Tabby(_Tabby, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class TabbyVol(LogVarianceForecaster):
    """Tabby on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TabbyVol", context: int = 1024, **kwargs):
        super().__init__(Tabby(**kwargs), alias, context)


__all__ = ["Tabby", "TabbyVol"]
