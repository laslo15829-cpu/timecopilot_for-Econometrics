"""Evaluation & risk layer.

Plugged on the engine (TimeCopilotForecaster) and the model zoo, like
GIFT-Eval: it takes a dataset and models, and returns tables and factual
text. It knows nothing of the agent or the LLM.
"""

from .config import EvalConfig
from .estimation import EstimationResult
from .targets import TARGETS, TargetSpec, get_target, target_from_text
from .variance import plot as plot_volatility
from .variance import report as volatility_report

__all__ = [
    "EstimationResult",
    "EvalConfig",
    "TARGETS",
    "TargetSpec",
    "get_target",
    "target_from_text",
    "plot_volatility",
    "volatility_report",
]
