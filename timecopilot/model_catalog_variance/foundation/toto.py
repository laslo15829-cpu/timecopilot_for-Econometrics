from foundationforecast.models.toto import Toto as _Toto

from ...models.utils.forecaster import Forecaster


class Toto(_Toto, Forecaster):
    pass


__all__ = ["Toto"]
