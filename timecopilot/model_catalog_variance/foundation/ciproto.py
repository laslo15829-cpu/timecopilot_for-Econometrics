from foundationforecast.models.ciproto import CIProto as _CIProto

from ...models.utils.forecaster import Forecaster


class CIProto(_CIProto, Forecaster):
    pass


__all__ = ["CIProto"]
