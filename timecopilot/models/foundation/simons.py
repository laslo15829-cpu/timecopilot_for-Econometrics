from foundationforecast.models.simons import Simons as _Simons

from ..utils.forecaster import Forecaster


class Simons(_Simons, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True
    exogenous = True


__all__ = ["Simons"]
