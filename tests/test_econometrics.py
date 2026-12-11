"""Econometric models of the level with regressors, and Granger tests."""

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace.sarimax import SARIMAX as SMSARIMAX

from timecopilot.evaluation import mean
from timecopilot.evaluation.measures import granger_pvalue
from timecopilot.models.econometrics import (
    ARDL,
    SARIMAX,
    UnobservedComponentsX,
    schwert_lags,
)
from timecopilot.utils.experiment_handler import DatasetParams, ExperimentDatasetParser

H = 12
BETA = 3.0


def _dataset():
    rng = np.random.default_rng(3)
    n = 144
    t = np.arange(n)
    x = rng.normal(size=n).cumsum()
    y = 100 + 0.5 * t + 20 * np.sin(2 * np.pi * t / 12) + BETA * x
    y = y + rng.normal(0, 1, n)
    df = pd.DataFrame(
        {
            "unique_id": "s",
            "ds": pd.date_range("2000-01-01", periods=n, freq="MS"),
            "y": y,
            "x": x,
        }
    )
    params = DatasetParams(freq="MS", h=H, seasonality=12)
    future = df.iloc[132:][["unique_id", "ds", "x"]]
    ds = ExperimentDatasetParser._finalize_params(
        params, df.iloc[:132], "mean", None, future
    )
    return ds, y[132:]


@pytest.mark.parametrize("model", [SARIMAX(), ARDL(), UnobservedComponentsX()])
def test_models_recover_the_regression_coefficient(model):
    ds, actual = _dataset()
    fcst, _, text = mean.forecast(ds, model)
    fit = model.fits_["s"]
    beta = next(v for k, v in fit.params.items() if "x" in k and ".L1" not in k)
    assert abs(beta - BETA) < 0.3
    assert set(fit.std_errors) == set(fit.params) == set(fit.pvalues)
    assert "s.e." in text and "Ljung-Box" in text
    assert np.abs(fcst[model.alias] - actual).mean() < 5


def test_sarimax_matches_statsmodels_with_the_chosen_order():
    ds, _ = _dataset()
    m = SARIMAX()
    mean.forecast(ds, m)
    spec = m.fits_["s"].specification
    full = mean.with_exog(ds)
    res = SMSARIMAX(full["y"].to_numpy(), exog=full[["x"]].to_numpy(), **spec).fit(
        disp=False
    )
    assert np.allclose(list(m.fits_["s"].params.values()), res.params, rtol=1e-4)


def test_ardl_lags_are_chosen_once_by_bic():
    from statsmodels.tsa.ardl import ardl_select_order

    ds, _ = _dataset()
    full = mean.with_exog(ds)
    y, X = full["y"].to_numpy(), full[["x"]].to_numpy()
    fixed = ARDL().fixed_specification(y, "MS", X)
    assert not fixed.selects_specification
    maxlag = schwert_lags(len(y))
    ref = ardl_select_order(y, maxlag, X, maxlag, ic="bic", trend="c").model
    lags, *orders = ref.ardl_order
    assert fixed.specification == {"lags": lags, "order": dict(enumerate(orders))}
    # once chosen, a forecast on other data keeps the same lags
    fixed.forecast(
        full.iloc[:-12], h=H, freq="MS", X_df=full.iloc[-12:][["unique_id", "ds", "x"]]
    )
    assert fixed.fits_["s"].specification == fixed.specification


def test_intervals_come_from_the_standard_errors():
    from scipy import stats

    ds, _ = _dataset()
    m = SARIMAX()
    f = m.forecast(mean.with_exog(ds), h=H, freq="MS", level=[95], X_df=ds.X_df)
    full = mean.with_exog(ds)
    res = SMSARIMAX(
        full["y"].to_numpy(), exog=full[["x"]].to_numpy(), **m.fits_["s"].specification
    ).fit(disp=False)
    se = res.get_forecast(H, exog=ds.X_df[["x"]].to_numpy()).se_mean
    z = stats.norm.ppf(0.975)
    assert np.allclose(f["SARIMAX-hi-95"] - f["SARIMAX"], z * se, rtol=1e-4)
    assert np.allclose(f["SARIMAX"] - f["SARIMAX-lo-95"], z * se, rtol=1e-4)


def test_without_regressors_the_models_still_run():
    ds, _ = _dataset()
    for m in (SARIMAX(), ARDL(), UnobservedComponentsX()):
        f = m.forecast(ds.df, h=H, freq="MS")
        assert len(f) == H and np.isfinite(f[m.alias]).all()


def test_granger_detects_a_lagged_cause_and_not_noise():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=300), rng.normal(size=300)
    caused = 0.8 * np.r_[0, a[:-1]] + 0.3 * rng.normal(size=300)
    assert granger_pvalue(caused, a)[0] < 0.01
    assert granger_pvalue(a, b)[0] > 0.05


def test_granger_text_is_in_the_comparison():
    from timecopilot.models.stats import SeasonalNaive

    ds, _ = _dataset()
    _, _, note = mean.compare(ds, [SeasonalNaive()])
    assert 'Granger causality (null: "x does not cause y")' in note
    assert "s: x p=" in note
