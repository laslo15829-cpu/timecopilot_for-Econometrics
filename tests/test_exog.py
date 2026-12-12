"""Exogenous variables: split from the series, lagged or given, used by the
models that take regressors."""

import inspect

import numpy as np
import pandas as pd
import pytest

from timecopilot.evaluation import mean
from timecopilot.models.stats import AutoARIMA, AutoETS, SeasonalNaive
from timecopilot.utils.experiment_handler import (
    DatasetParams,
    ExperimentDatasetParser,
    split_exog,
)

H = 12


def _df(n=144, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = rng.normal(size=n).cumsum()
    y = 100 + 0.5 * t + 20 * np.sin(2 * np.pi * t / 12) + 3 * x + rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "unique_id": "s",
            "ds": pd.date_range("2000-01-01", periods=n, freq="MS"),
            "y": y,
            "x": x,
        }
    )


def _dataset(X_df=None, df=None):
    df = _df().iloc[:132] if df is None else df
    params = DatasetParams(freq="MS", h=H, seasonality=12)
    return ExperimentDatasetParser._finalize_params(params, df, "mean", None, X_df)


def _future():
    return _df().iloc[132:][["unique_id", "ds", "x"]]


def test_no_exog_leaves_the_series_alone():
    df = _df()[["unique_id", "ds", "y"]]
    assert split_exog(df, H, "MS", None) == (df, None, None, "")


def test_given_future_values_are_used_as_given():
    ds = _dataset(_future())
    assert list(ds.df.columns) == ["unique_id", "ds", "y"]
    assert list(ds.exog_df.columns) == ["unique_id", "ds", "x"]
    assert len(ds.df) == 132 and np.allclose(ds.X_df["x"], _future()["x"])
    assert "given by the user" in ds.exog_note


def test_without_future_values_exog_is_lagged_by_h():
    with pytest.warns(UserWarning, match="lagged by h=12"):
        ds = _dataset()
    raw = _df().iloc[:132]
    assert len(ds.df) == 132 - H  # the first h periods have no lagged value
    # the value used at date t is the one observed h periods before
    assert np.allclose(ds.exog_df["x"], raw["x"].iloc[: 132 - H])
    assert np.allclose(ds.X_df["x"], raw["x"].iloc[-H:])
    assert ds.X_df["ds"].min() > raw["ds"].max()


def test_lagged_exog_does_not_see_the_future():
    raw = _df().iloc[:132]
    changed = raw.copy()
    changed.loc[changed.index[-H:], "x"] += 100  # the last h values only
    with pytest.warns(UserWarning):
        a, b = _dataset(df=raw), _dataset(df=changed)
    pd.testing.assert_frame_equal(a.exog_df, b.exog_df)  # history unchanged


@pytest.mark.parametrize(
    ("future", "message"),
    [
        (lambda f: f.iloc[:-1], "the 12 periods after"),
        (lambda f: f.drop(columns="x"), "lacks the exogenous columns"),
        (lambda f: f.assign(ds=f["ds"] - pd.DateOffset(years=5)), "the 12 periods"),
    ],
)
def test_bad_future_values_are_refused(future, message):
    with pytest.raises(ValueError, match=message):
        _dataset(future(_future()))


def test_text_columns_are_refused():
    df = _df().iloc[:132].assign(label="a")
    with pytest.raises(ValueError, match="must be numeric"):
        _dataset(df=df)


def test_only_models_with_regressors_get_the_exog():
    ds = _dataset(_future())
    assert mean.uses_exog(ds, AutoARIMA())
    assert not mean.uses_exog(ds, AutoETS())
    _, _, note = mean.compare(ds, [AutoARIMA(), AutoETS(), SeasonalNaive()])
    assert "Used by: AutoARIMA; compared on y alone: AutoETS, SeasonalNaive" in note


def test_arimax_forecast_matches_statsforecast():
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA as SFAutoARIMA

    ds = _dataset(_future())
    fcst, _, _ = mean.forecast(ds, AutoARIMA())
    sf = StatsForecast(models=[SFAutoARIMA(season_length=12)], freq="MS")
    ref = sf.forecast(df=mean.with_exog(ds), h=H, X_df=ds.X_df)
    assert np.allclose(fcst["AutoARIMA"], ref["AutoARIMA"])


def test_variance_target_ignores_exog_columns():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "unique_id": "s",
            "ds": pd.bdate_range("2020-01-01", periods=400),
            "y": rng.standard_t(6, 400),
            "x": rng.normal(size=400),
        }
    )
    params = DatasetParams(freq="B", h=5, seasonality=5)
    with pytest.warns(UserWarning):
        ds = ExperimentDatasetParser._finalize_params(params, df, "variance")
    assert list(ds.df.columns) == ["unique_id", "ds", "y"]


def test_analyze_takes_future_exog_values():
    from timecopilot.agent import TimeCopilot

    for name in ("analyze", "forecast"):
        assert "X_df" in inspect.signature(getattr(TimeCopilot, name)).parameters
