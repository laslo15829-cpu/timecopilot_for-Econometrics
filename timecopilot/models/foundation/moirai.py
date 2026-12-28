from foundationforecast.models.moirai import Moirai as _Moirai

from ..utils.forecaster import Forecaster


class Moirai(_Moirai, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


__all__ = ["Moirai"]
