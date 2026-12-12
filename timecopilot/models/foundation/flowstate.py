from foundationforecast.models.flowstate import FlowState as _FlowState

from ..utils.forecaster import Forecaster, LogVarianceForecaster


class FlowState(_FlowState, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


class FlowStateVol(LogVarianceForecaster):
    """FlowState on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})

    def __init__(self, alias: str = "FlowStateVol", context: int = 1024, **kwargs):
        super().__init__(FlowState(**kwargs), alias, context)


__all__ = ["FlowState", "FlowStateVol"]
