from foundationforecast.models.timeh2o import TimeH2O as _TimeH2O

from ..utils.forecaster import Forecaster


class TimeH2O(_TimeH2O, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # the tiny checkpoint takes no regressors
        self.exogenous = self.supports_native_futr_exog()


__all__ = ["TimeH2O"]
