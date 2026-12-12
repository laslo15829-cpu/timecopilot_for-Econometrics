from foundationforecast.models.simons import Simons as _Simons

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class Simons(_Simons, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True
    exogenous = True


class SimonsVol(LogVarianceForecaster):
    """Simons on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "SimonsVol", context: int = 1024, **kwargs):
        super().__init__(Simons(**kwargs), alias, context)


__all__ = ["Simons", "SimonsVol"]
