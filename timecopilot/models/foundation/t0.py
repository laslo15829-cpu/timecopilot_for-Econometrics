from foundationforecast.models.t0 import T0 as _T0

from ..utils.forecaster import Forecaster


class T0(_T0, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True
    exogenous = True


__all__ = ["T0"]
