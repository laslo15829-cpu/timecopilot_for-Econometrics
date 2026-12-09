from foundationforecast.models.timestral import Timestral as _Timestral

from ..utils.forecaster import Forecaster


class Timestral(_Timestral, Forecaster):
    supported_targets = frozenset({"mean"})


__all__ = ["Timestral"]
