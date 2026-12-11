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
    assert TARGETS["variance"].compare_required
    assert not TARGETS["mean"].compare_required


def test_time_budget_skips_only_optional_models():
    y = _returns(400)
    df = pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2020-01-01", periods=400), "y": y}
    )
    # the optional model is listed first: the required ones still run first
    cv, skipped = one_step_cv(df, [AutoRidgeVol(), GARCH(), EWMA()], 20, 0.0)
    assert skipped == ["AutoRidgeVol"]
    assert {"GARCH", "EWMA"} <= set(cv.columns)
    assert "AutoRidgeVol" not in cv.columns


def test_refit_every_can_be_set_per_instance():
    model = AutoRidgeVol()
    model.refit_every = 5
    assert model.refit_every == 5
    assert AutoRidgeVol().refit_every == AutoRidgeVol.refit_every


def test_default_time_budget_is_seven_minutes():
    from timecopilot.evaluation.variance import TIME_BUDGET

    assert TIME_BUDGET == 7 * 60


def test_optional_model_in_a_child_process_gives_the_same_forecasts():
    y = _returns(400)
    df = pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2020-01-01", periods=400), "y": y}
    )
    model = AutoRidgeVol(num_samples=2)
    inside, _ = one_step_cv(df, [model], 20)  # no limit: this process
    child, skipped = one_step_cv(df, [model], 20, 600.0)  # spawned process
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
    cv, skipped = one_step_cv(df, [GARCH(), AutoRidgeVol()], 20, 1.0)
    assert skipped == ["AutoRidgeVol"] and "GARCH" in cv.columns
    assert time.perf_counter() - start < 30
