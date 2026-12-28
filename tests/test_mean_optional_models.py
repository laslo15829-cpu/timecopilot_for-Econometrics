"""The optional models of the mean (machine learning, neural, foundation): in
the default list, added by the LLM, within the time budget."""

import pickle
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ray.tune import choice

from timecopilot.agent import DEFAULT_MODELS, FOUNDATION_MODELS, TimeCopilot
from timecopilot.evaluation import mean
from timecopilot.evaluation.process import call_until
from timecopilot.models import ml, neural
from timecopilot.models.foundation import TimesFM
from timecopilot.models.stats import HistoricAverage, SeasonalNaive
from timecopilot.models.utils.preprocessing import Interpolated


def _dataset(n: int = 144, **kwargs) -> SimpleNamespace:
    t = np.arange(n)
    noise = np.random.default_rng(0).normal(0, 1, n)
    y = 100 + 0.5 * t + 10 * np.sin(2 * np.pi * t / 12) + noise
    ds = pd.date_range("2010-01-01", periods=n, freq="MS")
    return SimpleNamespace(
        df=pd.DataFrame({"unique_id": "s", "ds": ds, "y": y}),
        h=12,
        freq="MS",
        seasonality=12,
        exog_df=None,
        X_df=None,
        exog_note="",
        **kwargs,
    )


class _Broken(HistoricAverage):
    optional = True

    def forecast(self, *args, **kwargs):
        raise ValueError("series too short")


class _NoInterval(HistoricAverage):
    """As the machine learning and neural models: no `level`."""

    optional = True

    def forecast(self, df, h, freq=None, level=None, quantiles=None):
        if level is not None:
            raise ValueError("Level is not supported")
        return super().forecast(df, h, freq=freq)


def test_the_agent_can_add_every_family():
    optional = {m.alias for m in DEFAULT_MODELS if m.optional}
    assert {"AutoLGBM", "AutoNHITS", "Chronos", "TimesFM"} <= optional
    assert set(FOUNDATION_MODELS) <= optional
    for model in DEFAULT_MODELS:
        if model.optional:
            pickle.loads(pickle.dumps(model))


@pytest.mark.parametrize(
    ("repo_id", "exogenous"),
    [
        ("google/timesfm-2.0-500m-pytorch", False),
        ("google/timesfm-2.5-200m-pytorch", False),
        ("google/timesfm-3.0-pytorch", True),
    ],
)
def test_timesfm_has_the_tags_of_the_zoo(repo_id, exogenous):
    model = TimesFM(repo_id=repo_id)
    assert model.supported_targets == {"mean"} and model.optional
    assert model.supports_native_futr_exog() is exogenous
    tc = TimeCopilot(llm="test", forecasters=[model])
    assert "TimesFM" in tc.models_by_target["mean"]


@pytest.mark.parametrize("budget", [None, 300.0])
def test_a_failing_optional_model_does_not_stop_the_others(budget):
    ds = _dataset(time_budget=budget)
    models = [SeasonalNaive(), _Broken(alias="Broken"), _NoInterval(alias="Fine")]
    eval_df, cv, note = mean.compare(ds, models)
    assert "Fine" in eval_df and "Broken" not in eval_df and "Broken" not in cv
    assert "failed on these data): Broken (ValueError: series too short)" in note


def test_anomalies_of_a_model_without_intervals():
    ds = _dataset(time_budget=None)
    model = _NoInterval(alias="Fine")
    mean.compare(ds, [SeasonalNaive(), model])
    anomalies, text = mean.detect(ds, model, 95)
    assert len(anomalies) == 144 - 24  # every value after the first two seasons
    assert mean.COMPARISON_WINDOWS_NOTE not in text


def test_anomalies_fall_back_to_the_comparison_windows():
    ds = _dataset(time_budget=300.0)
    model = _NoInterval(alias="Fine")
    mean.compare(ds, [SeasonalNaive(), model])
    ds.deadline = time.perf_counter()  # no time left
    anomalies, text = mean.detect(ds, model, 95)
    assert len(anomalies) == mean.N_WINDOWS * 12
    assert mean.COMPARISON_WINDOWS_NOTE in text


@pytest.mark.parametrize("missing", [False, True])
def test_ml_searches_once_per_cross_validation(monkeypatch, missing):
    ds = _dataset()
    if missing:
        ds.df.loc[20, "y"] = np.nan
    lengths = []
    fit = ml.AutoMLForecast.fit

    def spy(self, df, **kwargs):
        lengths.append(len(df))
        return fit(self, df, **kwargs)

    monkeypatch.setattr(ml.AutoMLForecast, "fit", spy)
    base = ml.AutoRidge(num_samples=2, cv_n_windows=1)
    model = Interpolated(base) if missing else base
    cv = mean._cross_validation(ds, [model], 5)
    assert lengths == [144 - 5 * 12]  # on the data before the first window
    assert cv["AutoRidge"].notna().all() and len(cv) == 60
    assert base.found_ is None  # a forecast outside searches on its own data
    base.forecast(ds.df.dropna(), h=12, freq="MS")
    assert len(lengths) == 2


def test_neural_searches_once_per_cross_validation(monkeypatch):
    ds = _dataset()
    searches = []
    tune = neural._AutoNHITS._optuna_tune_model

    def spy(self, *args, **kwargs):
        searches.append(1)
        return tune(self, *args, **kwargs)

    monkeypatch.setattr(neural._AutoNHITS, "_optuna_tune_model", spy)
    model = neural.AutoNHITS().quick()
    model.overrides = {**(model.overrides or {}), "max_steps": choice([2])}
    cv = mean._cross_validation(ds, [model], 3)
    assert len(searches) == 1 and model.num_samples == 3
    assert cv["AutoNHITS"].notna().all() and len(cv) == 36


def test_estimate_leaves_the_optional_models_out_by_default():
    tc = TimeCopilot(llm="test", forecasters=[SeasonalNaive(), _Broken(alias="B")])
    result = tc.estimate(_dataset().df, freq="MS")
    assert not any(note.startswith("B ") for note in result.notes)


def test_call_until():
    assert call_until(120, max, 1, 2) == 2
    with pytest.raises(ValueError):
        call_until(120, int, "x")
    with pytest.raises(TimeoutError):
        call_until(0.5, time.sleep, 60)
    with pytest.raises(RuntimeError, match="exit code 3"):
        call_until(120, sys.exit, 3)


def test_the_script_of_the_user_is_not_run_again(tmp_path):
    # no `if __name__ == "__main__"` in the script, as in the quickstart
    script = tmp_path / "script.py"
    script.write_text(
        "from timecopilot.evaluation.process import call_until\n"
        "print('run')\n"
        "class Mine:\n"
        "    def f(self): return 'mine'\n"
        "print(call_until(120, Mine().f))\n"
    )
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=300
    )
    assert out.stdout.split() == ["run", "mine"], out.stderr
