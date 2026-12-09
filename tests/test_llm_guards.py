"""Guards against values invented or reused by the LLM (mean and variance)."""

import sys
from pathlib import Path

import pytest
from utilsforecast.data import generate_series

from timecopilot.agent import TimeCopilot
from timecopilot.models.stats import SeasonalNaive

sys.path.insert(0, str(Path(__file__).parent))
import test_mean_target_regression as mean  # noqa: E402


def _series():
    df = generate_series(n_series=1, freq="D", min_length=80, max_length=80)
    df["unique_id"] = df["unique_id"].astype(str)
    return df


# --- Level 1: no table from a previous run ----------------------------------


def test_previous_run_tables_are_forgotten(monkeypatch):
    tc = TimeCopilot(llm="test", forecasters=[SeasonalNaive()])
    for name in tc._RUN_STATE:
        setattr(tc, name, "from the previous run")
    seen = {}

    def fake_run_sync(**kwargs):
        seen.update({name: getattr(tc, name) for name in tc._RUN_STATE})
        raise RuntimeError("stop after the reset")

    monkeypatch.setattr(tc.forecasting_agent, "run_sync", fake_run_sync)
    with pytest.raises(RuntimeError, match="stop after the reset"):
        tc.analyze(_series(), h=2, freq="D", seasonality=1, target="mean")
    assert seen and all(value is None for value in seen.values())


# --- Level 2: the baseline is always compared --------------------------------


def test_seasonal_naive_is_always_compared():
    mean.SCRIPT[1] = ("cross_validation_tool", {"models": ["HistoricAverage"]})
    try:
        _, script, _, result = mean._run()
    finally:
        mean.SCRIPT[1] = ("cross_validation_tool", {"models": mean.CV_MODELS})
    assert "SeasonalNaive" in result.eval_df.columns
    assert "SeasonalNaive" in script.tool_returns["cross_validation_tool"]
