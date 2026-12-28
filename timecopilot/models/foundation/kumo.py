from foundationforecast.models.kumo import Kumo as _Kumo

from ..utils.forecaster import Forecaster


class Kumo(_Kumo, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


__all__ = ["Kumo"]
