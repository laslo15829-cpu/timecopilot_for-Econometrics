from foundationforecast.models.tafsut import Tafsut as _Tafsut

from ..utils.forecaster import Forecaster


class Tafsut(_Tafsut, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


__all__ = ["Tafsut"]
