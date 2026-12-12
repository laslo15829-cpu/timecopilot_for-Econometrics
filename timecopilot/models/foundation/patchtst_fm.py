from foundationforecast.models.patchtst_fm import PatchTSTFM as _PatchTSTFM

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class PatchTSTFM(_PatchTSTFM, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class PatchTSTFMVol(LogVarianceForecaster):
    """PatchTSTFM on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "PatchTSTFMVol", context: int = 1024, **kwargs):
        super().__init__(PatchTSTFM(**kwargs), alias, context)


__all__ = ["PatchTSTFM", "PatchTSTFMVol"]
