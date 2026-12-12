from foundationforecast.models.ciproto import CIProto as _CIProto

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class CIProto(_CIProto, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True
    exogenous = True


class CIProtoVol(LogVarianceForecaster):
    """CIProto on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "CIProtoVol", context: int = 1024, **kwargs):
        super().__init__(CIProto(**kwargs), alias, context)


__all__ = ["CIProto", "CIProtoVol"]
