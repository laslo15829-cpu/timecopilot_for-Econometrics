from foundationforecast.models.timesfm import TimesFM as _TimesFM
from foundationforecast.models.timesfm import (
    _TimesFMV1,
    _TimesFMV2_p5,
    _TimesFMV3,
)

from ..utils.forecaster import Forecaster


# foundationforecast's TimesFM(...) returns an object of the class of its
# checkpoint: each class gets the tags here, or the agent cannot read them
class TimesFMV1(_TimesFMV1, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class TimesFMV2p5(_TimesFMV2_p5, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class TimesFMV3(_TimesFMV3, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True
    exogenous = True


_VERSIONS = {
    _TimesFMV1: TimesFMV1,
    _TimesFMV2_p5: TimesFMV2p5,
    _TimesFMV3: TimesFMV3,
}


class TimesFM(_TimesFM, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True
    exogenous = True  # the 3.0 checkpoint only: see the classes above

    def __new__(cls, *args, **kwargs):
        model = super().__new__(cls, *args, **kwargs)
        model.__class__ = _VERSIONS[type(model)]
        return model


__all__ = ["TimesFM"]
