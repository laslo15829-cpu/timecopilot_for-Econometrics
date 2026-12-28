from foundationforecast.models.sundial import Sundial as _Sundial

from ..utils.forecaster import Forecaster


class Sundial(_Sundial, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


__all__ = ["Sundial"]
