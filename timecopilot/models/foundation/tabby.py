from foundationforecast.models.tabby import Tabby as _Tabby

from ..utils.forecaster import Forecaster


class Tabby(_Tabby, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


__all__ = ["Tabby"]
