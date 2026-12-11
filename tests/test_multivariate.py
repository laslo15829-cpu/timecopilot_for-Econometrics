"""Multivariate models of the level (VAR, VECM, VARMA, dynamic factor)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.tsa.api import VAR as SMVAR
from statsmodels.tsa.vector_ar.vecm import VECM as SMVECM
from statsmodels.tsa.vector_ar.vecm import select_coint_rank

from timecopilot.evaluation import mean
from timecopilot.models.econometrics import (
    VAR,
    VARMA,
    VECM,
    DynamicFactor,
    schwert_lags,
)
from timecopilot.models.stats import SeasonalNaive
from timecopilot.utils.experiment_handler import DatasetParams, ExperimentDatasetParser

H = 6
N = 150


def _panel(cointegrated=True, seed=1, exog=False):
    rng = np.random.default_rng(seed)
    trend = rng.normal(size=N).cumsum()
    if cointegrated:
        a = trend + rng.normal(0, 0.5, N)
        b = 0.8 * np.r_[0, a[:-1]] + rng.normal(0, 0.5, N)
    else:
        a, b = rng.normal(size=N).cumsum(), rng.normal(size=N).cumsum()
    ds = pd.date_range("2000-01-01", periods=N, freq="MS")
    frames = []
    x = rng.normal(size=N)
    for uid, v in (("a", a), ("b", b)):
        f = pd.DataFrame({"unique_id": uid, "ds": ds, "y": v})
        if exog:
            f["y"] = f["y"] + 3.0 * x
            f["x"] = x
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def _dataset(df, X_df=None):
    params = DatasetParams(freq="MS", h=H, seasonality=12)
    return ExperimentDatasetParser._finalize_params(params, df, "mean", None, X_df)


def _wide(df):
    return df.pivot(index="ds", columns="unique_id", values="y")


def test_var_matches_statsmodels_with_the_aic_lag():
    df = _panel()
    Y = _wide(df)
    lags = max(int(SMVAR(Y).select_order(schwert_lags(N)).aic), 1)
    f = VAR().forecast(df, h=H, freq="MS")
    ref = SMVAR(Y).fit(lags).forecast(Y.to_numpy()[-lags:], H)
    assert np.allclose(f.loc[f.unique_id == "a", "VAR"], ref[:, 0])
    assert np.allclose(f.loc[f.unique_id == "b", "VAR"], ref[:, 1])


def test_var_intervals_come_from_the_forecast_covariance():
    df = _panel()
    m = VAR()
    f = m.forecast(df, h=H, freq="MS", level=[95])
    Y = _wide(df)
    res = SMVAR(Y).fit(m.fits_["a, b"].specification["lags"])
    se = np.sqrt(np.diagonal(res.forecast_cov(H), axis1=1, axis2=2))
    z = stats.norm.ppf(0.975)
    a = f[f.unique_id == "a"]
    assert np.allclose(a["VAR-hi-95"] - a["VAR"], z * se[:, 0])


def test_vecm_rank_is_johansen_trace_test():
    for cointegrated, expected in ((True, 1), (False, 0)):
        df = _panel(cointegrated)
        m = VECM()
        f = m.forecast(df, h=H, freq="MS")
        spec = m.fits_["a, b"].specification
        Y = _wide(df)
        rank = select_coint_rank(Y, 0, spec["k_ar_diff"], method="trace", signif=0.05)
        assert spec["coint_rank"] == rank.rank == expected
        ref = SMVECM(Y, deterministic="co", **spec).fit().predict(H)
        assert np.allclose(f.loc[f.unique_id == "a", "VECM"], ref[:, 0])
        assert "Johansen trace" in m.inference_text()


def test_specification_is_chosen_once_on_the_history(monkeypatch):
    ds = _dataset(_panel())
    seen = []
    original = VAR.fixed_specification

    def spy(self, y, freq, X=None):
        seen.append(len(y))
        return original(self, y, freq, X)

    monkeypatch.setattr(VAR, "fixed_specification", spy)
    mean.compare(ds, [SeasonalNaive(), VAR()])
    assert seen == [mean.history(ds)["ds"].nunique()]


def test_comparison_names_the_granger_direction():
    ds = _dataset(_panel())
    _, _, note = mean.compare(ds, [SeasonalNaive(), VAR(), VECM()])
    lines = dict(line.split(": p=") for line in note.splitlines() if " -> " in line)
    assert float(lines["a -> b"].split()[0]) < 0.01
    assert float(lines["b -> a"].split()[0]) > 0.05


def test_one_series_leaves_the_multivariate_models_out():
    df = _panel()
    ds = _dataset(df[df.unique_id == "a"])
    eval_df, _, note = mean.compare(ds, [SeasonalNaive(), VAR(), VECM()])
    assert "VAR" not in eval_df.columns
    assert "Left out: VAR, VECM" in note
    with pytest.raises(ValueError, match="at least two series"):
        mean.forecast(ds, VAR())


def test_series_on_different_dates_are_refused():
    df = _panel()
    df = df.drop(df.index[(df.unique_id == "b")][:3])
    with pytest.raises(ValueError, match="same dates"):
        VAR().forecast(df, h=H, freq="MS")


def test_common_regressor_enters_once_and_is_recovered():
    df = _panel(exog=True)
    train = df[df.ds < df.ds.max() - pd.DateOffset(months=H - 1)]
    future = df[~df.index.isin(train.index)][["unique_id", "ds", "x"]]
    ds = _dataset(train, future)
    m = VAR()
    mean.forecast(ds, m)
    params = m.fits_["a, b"].params
    assert [k for k in params if k.endswith(": x")] == ["a: x", "b: x"]
    assert abs(params["a: x"] - 3.0) < 0.3


@pytest.mark.parametrize("model", [DynamicFactor(), VARMA()])
def test_state_space_models_forecast_on_the_scale_of_the_series(model):
    df = _panel()
    f = model.forecast(df, h=H, freq="MS", level=[80])
    last = _wide(df).iloc[-1]
    for uid in ("a", "b"):
        fc = f.loc[f.unique_id == uid, model.alias].to_numpy()
        assert np.isfinite(fc).all()
        assert abs(fc[0] - last[uid]) < 5 * _wide(df)[uid].diff().std()
    fit = model.fits_["a, b"]
    assert set(fit.params) == set(fit.std_errors) == set(fit.pvalues)


def test_anomalies_of_a_multivariate_model_are_out_of_sample():
    ds = _dataset(_panel())
    anomalies, text = mean.detect(ds, VAR(), 95)
    assert (anomalies["ds"] > anomalies["cutoff"]).all()
    assert set(anomalies["unique_id"]) == {"a", "b"}
    assert "VAR" in text
