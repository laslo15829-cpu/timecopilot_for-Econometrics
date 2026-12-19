"""Fast comparison of the variance models: global models searched once then
re-estimated every `refit_every` days, two tiers of models, no look-ahead."""

import time

import numpy as np
import pandas as pd
import pytest

from timecopilot.evaluation.targets import TARGETS
from timecopilot.evaluation.variance import one_step_cv
from timecopilot.models.ml import AutoRidgeVol
from timecopilot.models.stats import EWMA, GARCH, AutoETSVol, RiskMetrics2006


def _returns(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_t(6, n)


@pytest.mark.parametrize("model", [EWMA(), RiskMetrics2006()])
def test_fixed_recursion_does_not_see_test_days(model):
    # the last return enters no forecast: changing it changes none of them
    y = _returns(1270)
    a, _ = model.one_step_variance(y, 250)
    y[-1] *= 10
    b, _ = type(model)().one_step_variance(y, 250)
    np.testing.assert_array_equal(a, b)


def test_global_model_refit_does_not_see_test_days():
    y = _returns(600)
    a, fits_a = AutoRidgeVol(num_samples=2).one_step_variance(y, 50)
    y[-1] *= 10
    b, _ = AutoRidgeVol(num_samples=2).one_step_variance(y, 50)
    assert np.isfinite(a).all() and all(f.params for f in fits_a)
    np.testing.assert_allclose(a, b)


def test_tiers():
    assert not GARCH.optional and not AutoETSVol.optional
    assert AutoRidgeVol.optional and AutoRidgeVol.batch_one_step is False
    # both targets always compare their models that are not optional (the
    # mean since PR 15)
    assert TARGETS["variance"].compare_required
    assert TARGETS["mean"].compare_required


def test_time_budget_skips_only_optional_models():
    y = _returns(400)
    df = pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2020-01-01", periods=400), "y": y}
    )
    # the optional model is listed first: the required ones still run first
    # no time on top of the required models
    cv, skipped, _, _ = one_step_cv(df, [AutoRidgeVol(), GARCH(), EWMA()], 20, 0.0)
    assert skipped == ["AutoRidgeVol"]
    assert {"GARCH", "EWMA"} <= set(cv.columns)
    assert "AutoRidgeVol" not in cv.columns


def test_refit_every_can_be_set_per_instance():
    model = AutoRidgeVol()
    model.refit_every = 5
    assert model.refit_every == 5
    assert AutoRidgeVol().refit_every == AutoRidgeVol.refit_every


def test_default_time_budget_is_seven_minutes_for_the_whole_analysis():
    from timecopilot.evaluation.variance import TIME_BUDGET

    assert TIME_BUDGET == 7 * 60
    assert TARGETS["variance"].time_budget == TIME_BUDGET
    assert TARGETS["mean"].time_budget == 7 * 60  # since PR 21 (EvalConfig)


def test_var_backtest_of_an_optional_model_stops_at_the_deadline():
    from timecopilot.evaluation.variance import detect
    from timecopilot.utils.experiment_handler import ExperimentDataset

    y = _returns(400)
    df = pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2020-01-01", periods=400), "y": y}
    )
    dataset = ExperimentDataset(df=df, freq="B", h=1, seasonality=5, target="variance")
    dataset.deadline = time.perf_counter()  # no time left
    bt, text = detect(dataset, AutoRidgeVol(), 99)
    assert bt is None and "time budget" in text
    bt, _ = detect(dataset, GARCH(), 99)  # required models always run
    assert bt is not None


def test_optional_model_in_a_child_process_gives_the_same_forecasts():
    y = _returns(400)
    df = pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2020-01-01", periods=400), "y": y}
    )
    model = AutoRidgeVol(num_samples=2)
    inside, _, _, _ = one_step_cv(df, [model], 20)  # no limit: this process
    child, skipped, _, _ = one_step_cv(df, [model], 20, 1200.0)  # spawned process
    assert skipped == []
    np.testing.assert_allclose(child["AutoRidgeVol"], inside["AutoRidgeVol"])


def test_optional_models_can_be_sent_to_a_child_process():
    import pickle

    from timecopilot.agent import DEFAULT_VARIANCE_MODELS

    for model in DEFAULT_VARIANCE_MODELS:
        if model.optional:
            pickle.loads(pickle.dumps(model))


def test_optional_model_is_stopped_at_the_time_budget():
    y = _returns(400)
    df = pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2020-01-01", periods=400), "y": y}
    )
    start = time.perf_counter()
    cv, skipped, deadline, _ = one_step_cv(df, [GARCH(), AutoRidgeVol()], 20, 2.0)
    assert skipped == ["AutoRidgeVol"] and "GARCH" in cv.columns
    # `skipped` shows the stop; the bound only checks the call did not wait
    # for the model. 60 s rather than 30: under a loaded test run (xdist
    # workers) the spawned process and GARCH take longer.
    assert time.perf_counter() - start < 60
    assert deadline is not None


def test_budget_starts_after_the_required_models():
    # the required models take their time; the budget is counted after them
    y = _returns(400)
    df = pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2020-01-01", periods=400), "y": y}
    )
    start = time.perf_counter()
    _, _, deadline, _ = one_step_cv(df, [GARCH(), EWMA()], 20, 60.0)
    end = time.perf_counter()
    assert deadline is not None
    # The budget starts inside the call, after the required models: within
    # [start, end] shifted by 60 s, and after most of the call's time (the
    # required models; only the concatenation of the forecasts follows).
    # Relative rather than a fixed 1 s tolerance, which a loaded machine
    # can exceed.
    assert start + 60.0 <= deadline <= end + 60.0
    assert deadline - 60.0 - start >= 0.5 * (end - start)
