from foundationforecast.models.kumo import Kumo as _Kumo

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class Kumo(_Kumo, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class KumoVol(LogVarianceForecaster):
    """Kumo on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "KumoVol", context: int = 1024, **kwargs):
        super().__init__(Kumo(**kwargs), alias, context)


__all__ = ["Kumo", "KumoVol"]
