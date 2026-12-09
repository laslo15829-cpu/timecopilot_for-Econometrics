"""Guards against values invented or reused by the LLM (mean and variance)."""

import pytest
from utilsforecast.data import generate_series

from timecopilot.agent import TimeCopilot
from timecopilot.models.stats import SeasonalNaive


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
