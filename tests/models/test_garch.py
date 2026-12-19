import numpy as np
import pandas as pd
import pytest
from arch import arch_model
from arch.univariate import Normal

from timecopilot.models.stats import EWMA, GARCH, AutoGARCH
from timecopilot.models.utils.forecaster import VolatilityForecaster


def _returns(n=1000, seed=0, uid="s1"):
    sim = arch_model(None, mean="Zero", vol="GARCH", p=1, q=1, dist="normal")
    # arch draws from an unseeded generator of its own: seeded here, so that
    # the data do not change from one run (or test order) to the next
    sim.distribution = Normal(seed=np.random.default_rng(1234))
    y = sim.simulate([0.05, 0.08, 0.9], n, burn=200, initial_value=None)["data"]
    if seed:
        y = y + np.random.default_rng(seed).normal(0, 0.01, n)
    ds = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame({"unique_id": uid, "ds": ds, "y": y.to_numpy()})


def test_garch_is_a_volatility_forecaster():
    assert issubclass(GARCH, VolatilityForecaster)
    assert GARCH.supported_targets == frozenset({"variance"})


def test_forecast_shape_and_dates():
    df = pd.concat([_returns(uid="a"), _returns(seed=1, uid="b")])
    out = GARCH().forecast(df, h=5, freq="D")
    assert list(out.columns) == ["unique_id", "ds", "GARCH"]
    assert len(out) == 10
    assert (out["GARCH"] > 0).all()
    assert out.loc[out.unique_id == "a", "ds"].iloc[0] == df["ds"].max() + pd.Timedelta(
        days=1
    )


def test_matches_arch_directly():
    df = _returns()
    out = GARCH().forecast(df, h=3, freq="D")
    res = arch_model(df["y"].to_numpy(), mean="Zero", dist="t", rescale=False).fit(
        disp="off", show_warning=False
    )
    expected = res.forecast(horizon=3, reindex=False).variance.to_numpy()[-1]
    np.testing.assert_allclose(out["GARCH"].to_numpy(), expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"o": 1},
        {"vol": "EGARCH", "method": "simulation", "simulations": 200},
        {"power": 1.0, "o": 1, "method": "simulation", "simulations": 200},
        {"dist": "normal"},
    ],
)
def test_variants(kwargs):
    out = GARCH(**kwargs).forecast(_returns(), h=3, freq="D")
    assert np.isfinite(out["GARCH"]).all() and (out["GARCH"] > 0).all()


def test_fallback_to_sample_variance(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("timecopilot.models.stats.arch_model", boom)
    df = _returns()
    out = GARCH().forecast(df, h=4, freq="D")
    np.testing.assert_allclose(out["GARCH"], np.var(df["y"], ddof=1))


def test_level_is_refused():
    with pytest.raises(ValueError):
        GARCH().forecast(_returns(), h=2, freq="D", level=[95])


def test_ewma_is_flat_and_positive():
    out = EWMA().forecast(_returns(), h=5, freq="D")
    assert EWMA.supported_targets == frozenset({"variance"})
    assert out["EWMA"].nunique() == 1 and (out["EWMA"] > 0).all()


def test_autogarch_selects_a_model():
    model = AutoGARCH(vols=("GARCH", "GJR"), max_p=1, max_q=1, dists=("normal", "t"))
    out = model.forecast(_returns(), h=3, freq="D")
    assert AutoGARCH.supported_targets == frozenset({"variance"})
    assert model.selected_ is not None
    assert model.selected_[0] in ("GARCH", "GJR")
    assert np.isfinite(out["AutoGARCH"]).all() and (out["AutoGARCH"] > 0).all()


def test_business_days_skip_weekends():
    df = pd.DataFrame(
        {
            "unique_id": "s",
            "ds": pd.bdate_range("2024-01-01", periods=500),
            "y": np.random.default_rng(0).standard_t(5, 500),
        }
    )
    fcst = GARCH().forecast(df, h=5, freq="B")
    assert (fcst["ds"].dt.dayofweek < 5).all()
