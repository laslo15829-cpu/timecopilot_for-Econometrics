from foundationforecast.models.tirex import TiRex as _TiRex

from ..utils.forecaster import Forecaster


class TiRex(_TiRex, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


__all__ = ["TiRex"]
