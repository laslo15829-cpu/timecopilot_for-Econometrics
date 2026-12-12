from foundationforecast.models.t0 import T0 as _T0

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class T0(_T0, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True
    exogenous = True


class T0Vol(LogVarianceForecaster):
    """T0 on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "T0Vol", context: int = 1024, **kwargs):
        super().__init__(T0(**kwargs), alias, context)


__all__ = ["T0", "T0Vol"]
