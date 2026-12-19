"""Days in fallback in the comparison of the variance models, and the
comparison of a series too short for the one-day-ahead protocol."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from timecopilot.evaluation import variance
from timecopilot.models.stats import EWMA, GARCH
from timecopilot.models.utils.forecaster import VolatilityFit, VolatilityForecaster


class _Flaky(VolatilityForecaster):
    """A variance model whose estimation fails one call out of `every`."""

    def __init__(self, every: int, alias: str = "Flaky"):
        self.every = every
        self.alias = alias
        self.calls = 0

    def _forecast_variance(self, y, h):
        self.calls += 1
        if self.every and self.calls % self.every == 0:
            raise RuntimeError("did not converge")
        self._last_fit = VolatilityFit(params={"c": 1.0})
        return np.full(h, float(np.mean(y[-20:] ** 2)))


def _returns(n, seed=0):
    rng = np.random.default_rng(seed)
    ds = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"unique_id": "r", "ds": ds, "y": rng.standard_t(6, n)})


def _dataset(n, h=5):
    return SimpleNamespace(df=_returns(n), h=h, freq="B", time_budget=None)


def test_fit_of_a_failed_day_is_flagged():
    _, fits = _Flaky(every=2).one_step_variance(_returns(300)["y"].to_numpy(), 10)
    assert [f.fallback for f in fits] == [i % 2 == 1 for i in range(10)]


def test_days_in_fallback_are_counted_per_model():
    df = _returns(400)
    _, _, _, fallback = variance.one_step_cv(df, [_Flaky(every=4), EWMA()], 100)
    assert fallback["Flaky"] == 0.25
    assert fallback["EWMA"] == 0.0


def test_model_over_the_threshold_is_not_ranked():
    eval_df, cv, note = variance.compare(
        _dataset(600), [_Flaky(every=3), _Flaky(every=0, alias="Steady"), EWMA()]
    )
    assert cv is not None
    assert "Flaky" not in eval_df.columns and "Flaky" not in cv.columns
    assert {"Steady", "EWMA"} <= set(eval_df.columns)
    assert "Flaky 33.0%" in note
    assert "Not ranked (more than 5% of days in fallback): Flaky." in note


def test_model_under_the_threshold_is_ranked_and_its_days_are_shown():
    eval_df, _, note = variance.compare(_dataset(600), [_Flaky(every=50), EWMA()])
    assert "Flaky" in eval_df.columns
    assert "Flaky 2.0%" in note and "Not ranked" not in note


def test_no_fallback_is_said():
    _, _, note = variance.compare(_dataset(600), [GARCH(), EWMA()])
    assert "Days in fallback (estimation failed): none." in note


def test_threshold_is_read_from_the_dataset():
    dataset = _dataset(600)
    dataset.max_fallback_share = 0.5
    eval_df, _, _ = variance.compare(dataset, [_Flaky(every=3), EWMA()])
    assert "Flaky" in eval_df.columns


def test_short_series_uses_several_windows_and_says_so():
    eval_df, cv, note = variance.compare(_dataset(220, h=5), [GARCH(), EWMA()])
    assert cv is not None and cv["cutoff"].nunique() == variance._short_windows(
        _returns(220), 5
    )
    assert cv["cutoff"].nunique() >= 2
    assert note.startswith("Series too short for the one-day-ahead protocol")
    assert "Diebold-Mariano" in note or "same forecasts" in note
    assert "Model Confidence Set" in note
    assert {"GARCH", "EWMA"} <= set(eval_df.columns)


def test_shortest_series_gets_one_window_and_no_test():
    _, cv, note = variance.compare(_dataset(104, h=5), [GARCH(), EWMA()])
    assert cv is not None and cv["cutoff"].nunique() == 1
    assert "One window only: no Diebold-Mariano nor MCS test." in note
