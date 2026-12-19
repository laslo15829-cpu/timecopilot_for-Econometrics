"""EvalConfig: the settings of an evaluation in one place."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from timecopilot import EvalConfig, TimeCopilot
from timecopilot.evaluation import mean, variance
from timecopilot.models.stats import AutoARIMA, HistoricAverage, SeasonalNaive

sys.path.insert(0, str(Path(__file__).parent))
from test_end_to_end import H, _llm, _monthly  # noqa: E402


def test_defaults_are_the_behaviour_of_the_package():
    config = EvalConfig()
    assert config.n_windows == mean.N_WINDOWS == 5
    assert config.test_days == variance.TEST_DAYS == 250
    # the mean target has a budget too, as the variance: 7 minutes
    assert config.time_budget_mean == config.time_budget_variance == 7 * 60
    assert config.max_fallback_share == variance.MAX_FALLBACK_SHARE == 0.05


@pytest.mark.parametrize(
    "bad", [{"n_windows": 0}, {"test_days": 10}, {"max_fallback_share": 1.5}]
)
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        EvalConfig(**bad)


def test_one_budget_for_both_targets():
    config = EvalConfig().with_time_budget(60.0)
    assert config.time_budget("mean") == config.time_budget("variance") == 60.0


def test_apply_writes_the_settings_on_the_dataset():
    dataset = SimpleNamespace(target="variance")
    EvalConfig(test_days=100, time_budget_variance=30.0).apply(dataset)
    assert dataset.test_days == 100 and dataset.time_budget == 30.0
    assert dataset.n_windows == 5 and dataset.max_fallback_share == 0.05


def test_mean_windows_follow_the_config():
    df = _monthly(n=120)
    dataset = SimpleNamespace(df=df, h=6, seasonality=12, n_windows=3)
    assert mean.n_windows(dataset) == 3
    dataset.n_windows = 50  # more than the series holds: fewer windows
    assert mean.n_windows(dataset) == (120 - 24) // 6


def test_variance_days_follow_the_config():
    ds = pd.bdate_range("2015-01-01", periods=900)
    df = pd.DataFrame({"unique_id": "r", "ds": ds, "y": np.zeros(900)})
    assert variance._periods(df) == (250, 250)
    assert variance._periods(df, 100) == (100, 100)


class _Optional(HistoricAverage):
    """An optional model (as the machine learning ones)."""

    optional = True

    def __init__(self):
        super().__init__(alias="SlowOptional")


def test_mean_budget_skips_only_the_optional_models():
    df = _monthly(n=96)
    dataset = SimpleNamespace(
        df=df,
        h=H,
        freq="MS",
        seasonality=12,
        exog_df=None,
        X_df=None,
        time_budget=0.0,
    )
    eval_df, cv, note = mean.compare(dataset, [SeasonalNaive(), _Optional()])
    assert "SlowOptional" not in eval_df.columns and "SlowOptional" not in cv
    assert "SeasonalNaive" in eval_df.columns
    assert "Not compared (time budget of the analysis reached): SlowOptional." in note
    # no limit: the optional model is compared
    eval_df, _, _ = mean.compare(
        replace_ns(dataset, time_budget=None), [SeasonalNaive(), _Optional()]
    )
    assert "SlowOptional" in eval_df.columns


def replace_ns(ns, **changes):
    return SimpleNamespace(**{**vars(ns), **changes})


def test_config_of_the_run_is_in_the_result_and_the_report():
    df = _monthly()
    config = EvalConfig(n_windows=3)
    tc = TimeCopilot(
        llm=_llm(["SeasonalNaive", "AutoARIMA"], "AutoARIMA"),
        forecasters=[SeasonalNaive(), AutoARIMA()],
        config=config,
    )
    result = tc.analyze(df, h=H, freq="MS", seasonality=12, plot=False)
    assert result.config == config
    assert result.cv_df is not None and result.cv_df["cutoff"].nunique() == 3
    assert result.report.rstrip().endswith(f"{config.text()}")
    # a config given to analyze wins for that run
    other = replace(config, n_windows=2)
    tc2 = TimeCopilot(
        llm=_llm(["SeasonalNaive", "AutoARIMA"], "AutoARIMA"),
        forecasters=[SeasonalNaive(), AutoARIMA()],
        config=config,
    )
    result = tc2.analyze(df, h=H, freq="MS", seasonality=12, plot=False, config=other)
    assert result.config == other
    assert result.cv_df is not None and result.cv_df["cutoff"].nunique() == 2


def test_time_budget_argument_sets_both_targets():
    tc = TimeCopilot(llm="test", forecasters=[SeasonalNaive()], time_budget=12.0)
    tc.dataset = SimpleNamespace(target="mean", df=_monthly())  # type: ignore[assignment]
    tc._prepare_prompt("q")
    assert tc.dataset.time_budget == 12.0
