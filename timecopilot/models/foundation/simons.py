from foundationforecast.models.simons import Simons as _Simons

from ..utils.forecaster import Forecaster


class Simons(_Simons, Forecaster):
    supported_targets = frozenset({"mean"})


__all__ = ["Simons"]
