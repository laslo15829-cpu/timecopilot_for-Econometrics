from foundationforecast.models.flowstate import FlowState as _FlowState

from ..utils.forecaster import Forecaster


class FlowState(_FlowState, Forecaster):
    supported_targets = frozenset({"mean"})
    optional = True


__all__ = ["FlowState"]
