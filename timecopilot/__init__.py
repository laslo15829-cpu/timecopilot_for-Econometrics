import os

# The libraries under the models (foundationforecast cross-validation,
# statsforecast) print a tqdm progress bar for every window and every model:
# dozens of "5it [00:00, ...]" lines per analysis. Off by default; to see
# them, set TQDM_DISABLE to an empty string before importing timecopilot
# (tqdm reads "0" and "false" as true).
os.environ.setdefault("TQDM_DISABLE", "1")

from .agent import AsyncTimeCopilot, TimeCopilot  # noqa: E402
from .evaluation import EvalConfig  # noqa: E402
from .forecaster import TimeCopilotForecaster  # noqa: E402
from .models.utils.design import Design  # noqa: E402

__all__ = [
    "AsyncTimeCopilot",
    "Design",
    "EvalConfig",
    "TimeCopilot",
    "TimeCopilotForecaster",
]
