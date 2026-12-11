"""AR, HAR and in-mean GARCH: the mean of the returns in the variance target."""

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import GARCH as GARCHVol
from arch.univariate import StudentsT, ZeroMean

from timecopilot.evaluation.measures import add_risk_columns, tail_factors
from timecopilot.models.stats import ARGARCH, GARCH, HARGARCH, GARCHInMean
from timecopilot.models.utils.forecaster import VolatilityFit


def _returns(n=1500, seed=0):
    sim = ZeroMean(volatility=GARCHVol(), distribution=StudentsT(seed=seed))
    return sim.simulate([0.05, 0.1, 0.85, 6], n)["data"].to_numpy()


def _df(y):
    return pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2020-01-01", periods=len(y)), "y": y}
    )


def test_argarch_matches_arch_directly():
    y = _returns()
    m = ARGARCH()
    fcst = m.forecast(_df(y), h=3, freq="B")
    res = arch_model(y, mean="AR", lags=1, dist="t", rescale=False).fit(disp="off")
    ref = res.forecast(horizon=3, reindex=False)
    assert np.allclose(fcst["ARGARCH"], ref.variance.to_numpy()[-1], rtol=1e-4)
    assert np.allclose(m.fits_["s"].mean_forecast, ref.mean.to_numpy()[-1], rtol=1e-4)
    assert {"Const", "y[1]"} <= set(m.fits_["s"].params)


def test_hargarch_uses_corsi_lags():
    m = HARGARCH()
    m.forecast(_df(_returns()), h=1, freq="B")
    assert {"y[0:1]", "y[0:5]", "y[0:22]"} <= set(m.fits_["s"].params)


def test_garch_in_mean_variance_follows_arch_recursion():
    y = _returns()
    m = GARCHInMean()
    variance = m._forecast_variance(y, 3)
    fit = m._last_fit
    p = fit.params
    from arch.univariate import ARCHInMean

    res = ARCHInMean(
        y, volatility=GARCHVol(), distribution=StudentsT(), form="var"
    ).fit(disp="off")
    s2 = res.conditional_volatility[-1] ** 2
    one_step = p["omega"] + p["alpha[1]"] * res.resid[-1] ** 2 + p["beta[1]"] * s2
    assert np.isclose(variance[0], one_step, rtol=1e-6)
    assert np.allclose(fit.mean_forecast, p["Const"] + p["kappa"] * variance)
    assert set(fit.std_errors) == set(p)


def test_zero_mean_models_keep_an_empty_mean():
    m = GARCH()
    m.forecast(_df(_returns()), h=2, freq="B")
    assert m.fits_["s"].mean_forecast == ()


def test_var_includes_the_forecast_mean():
    f = pd.DataFrame(
        {
            "unique_id": ["a", "a"],
            "ds": pd.bdate_range("2024-01-01", periods=2),
            "M": 1.0,
        }
    )
    zero = VolatilityFit(params={"nu": 6.0}, dist="t")
    drift = VolatilityFit(params={"nu": 6.0}, dist="t", mean_forecast=(0.3, 0.2))
    out0 = add_risk_columns(f, "M", {"a": zero})
    out1 = add_risk_columns(f, "M", {"a": drift})
    q, _ = tail_factors(zero, 0.01)
    assert np.allclose(out0["M-VaR-99"], -q)
    assert np.allclose(out1["M-VaR-99"], -q - np.array([0.3, 0.2]))
    assert np.allclose(out1["M-mean"], [0.3, 0.2])


def test_mean_models_are_compared_by_default():
    from timecopilot.agent import DEFAULT_VARIANCE_MODELS

    aliases = {m.alias: m for m in DEFAULT_VARIANCE_MODELS}
    for name in ("ARGARCH", "HARGARCH", "GARCHInMean"):
        assert name in aliases and not aliases[name].optional
