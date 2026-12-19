"""No forecast may depend on a value observed after its cutoff: for every
default model of each target, values after a cutoff are changed and the
forecasts made at that cutoff must not move."""

import numpy as np
import pandas as pd
import pytest

from timecopilot.agent import DEFAULT_MODELS, DEFAULT_VARIANCE_MODELS
from timecopilot.evaluation import mean
from timecopilot.utils.experiment_handler import DatasetParams, ExperimentDatasetParser

H = 6
N = 120


def _panel(shock: float = 0.0, after=None) -> pd.DataFrame:
    """Two monthly series with a regressor x; values strictly after `after`
    are shifted by `shock`."""
    rng = np.random.default_rng(7)
    t = np.arange(N)
    ds = pd.date_range("2000-01-01", periods=N, freq="MS")
    common = rng.normal(size=N).cumsum()
    frames = []
    for uid in ("a", "b"):
        x = rng.normal(size=N)
        y = 50 + 0.2 * t + 5 * np.sin(2 * np.pi * t / 12) + common + 2 * x
        y = y + rng.normal(0, 0.5, N)
        frame = pd.DataFrame({"unique_id": uid, "ds": ds, "y": y, "x": x})
        if after is not None:
            later = frame["ds"] > after
            frame.loc[later, ["y", "x"]] += shock
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _cv(model, df):
    params = DatasetParams(freq="MS", h=H, seasonality=12)
    ds = ExperimentDatasetParser._finalize_params(params, df, "mean", None, None)
    return mean._cross_validation(ds, [model], mean.n_windows(ds))


# the estimators that do not forecast (PanelFE, IV2SLS, DML...) are left out of
# every comparison (mean.usable): they have no cross-validation to check
FORECASTERS = [m for m in DEFAULT_MODELS if m.forecasts]


@pytest.mark.parametrize("model", FORECASTERS, ids=lambda m: m.alias)
def test_mean_forecasts_ignore_values_after_their_cutoff(model):
    base = _cv(model, _panel())
    first = base["cutoff"].min()
    shocked = _cv(model, _panel(shock=100.0, after=first))
    keep = base["cutoff"] == first
    assert np.allclose(
        base.loc[keep, model.alias].to_numpy(),
        shocked.loc[shocked["cutoff"] == first, model.alias].to_numpy(),
    )
    # and the shock is seen by the later windows (the test is not vacuous)
    assert not np.allclose(
        base.loc[~keep, "y"].to_numpy(), shocked.loc[~keep, "y"].to_numpy()
    )


VARIANCE = [m for m in DEFAULT_VARIANCE_MODELS if not getattr(m, "optional", False)]


@pytest.mark.parametrize("model", VARIANCE, ids=lambda m: m.alias)
def test_variance_forecasts_ignore_later_returns(model):
    rng = np.random.default_rng(11)
    r = rng.standard_t(6, size=400) * 0.01
    n_test = 5
    base, _ = model.one_step_variance(r, n_test)
    shocked = r.copy()
    shocked[-3] = 0.5  # the third test day
    again, _ = model.one_step_variance(shocked, n_test)
    # forecasts up to that day were made before it; the later ones see it
    assert np.allclose(base[:3], again[:3])
    assert not np.allclose(base[3:], again[3:])
