from foundationforecast.models.toto import Toto as _Toto

from ..utils.forecaster import Forecaster


class Toto(_Toto, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


__all__ = ["Toto"]
