from foundationforecast.models.tirex import TiRex as _TiRex

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class TiRex(_TiRex, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class TiRexVol(LogVarianceForecaster):
    """TiRex on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "TiRexVol", context: int = 1024, **kwargs):
        super().__init__(TiRex(**kwargs), alias, context)


__all__ = ["TiRex", "TiRexVol"]
