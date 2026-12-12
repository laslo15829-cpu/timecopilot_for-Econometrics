import numpy as np
import pandas as pd
import pytest

from timecopilot.models.stats import GARCH, SeasonalNaive
from timecopilot.models.utils.forecaster import Residuals


def _returns(n=600, seed=0):
    rng = np.random.default_rng(seed)
    ds = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"unique_id": "r", "ds": ds, "y": rng.standard_t(5, n)})


def test_arch_model_keeps_its_standardized_residuals():
    df = _returns()
    model = GARCH()
    model.forecast(df, h=1, freq="B")
    res = model.residuals()["r"]
    assert isinstance(res, Residuals)
    assert res.standardized
    assert res.values.shape == (len(df), 1)
    # standardized residuals have a variance close to one
    assert abs(np.nanvar(res.values) - 1) < 0.2


def test_model_without_in_sample_residuals_returns_empty():
    assert SeasonalNaive().residuals() == {}


def _panel(n=120, seed=1):
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2010-01-01", periods=n, freq="MS")
    x = np.cumsum(rng.normal(size=n))
    y = 0.5 * x + rng.normal(size=n)
    return pd.DataFrame({"unique_id": "y", "ds": ds, "y": y, "x": x})


def test_ardl_residuals_are_least_squares_with_regressors():
    from timecopilot.models.econometrics import ARDL

    df = _panel()
    future = pd.DataFrame(
        {
            "unique_id": "y",
            "ds": pd.date_range(df["ds"].iloc[-1], periods=3, freq="MS")[1:],
            "x": df["x"].iloc[-1],
        }
    )
    model = ARDL()
    model.forecast(df, h=2, freq="MS", X_df=future)
    res = model.residuals()["y"]
    assert res.ols and not res.standardized
    assert res.regressors.shape[0] == res.values.shape[0]
    assert np.all(res.regressors[:, 0] == 1)
    assert res.n_params == len(model.fits_["y"].params)


def test_sarimax_residuals_skip_the_diffuse_start():
    from timecopilot.models.econometrics import SARIMAX

    df = _panel()
    model = SARIMAX()
    model.forecast(df, h=2, freq="MS")
    res = model.residuals()["y"]
    assert not res.ols
    assert res.values.shape[0] < len(df)


def test_var_residuals_have_one_column_per_equation():
    from timecopilot.models.econometrics import VAR

    rng = np.random.default_rng(2)
    ds = pd.date_range("2010-01-01", periods=120, freq="MS")
    df = pd.concat(
        pd.DataFrame({"unique_id": u, "ds": ds, "y": rng.normal(size=120)})
        for u in ("a", "b")
    )
    model = VAR()
    model.forecast(df, h=2, freq="MS")
    (res,) = model.residuals().values()
    assert res.names == ("a", "b")
    assert res.values.shape[1] == 2 and res.ols


def test_residual_tests_match_statsmodels():
    from statsmodels.stats.diagnostic import (
        acorr_ljungbox,
        breaks_cusumolsresid,
        het_arch,
        het_breuschpagan,
    )

    from timecopilot.evaluation import measures

    rng = np.random.default_rng(0)
    e = rng.normal(size=300)
    X = np.column_stack([np.ones(300), rng.normal(size=(300, 2))])
    out = measures.residual_tests(e, X, ols=True, n_params=3)
    lb = acorr_ljungbox(e, lags=[10])
    assert out["ljungbox"][1] == pytest.approx(lb["lb_pvalue"].iloc[0])
    lb2 = acorr_ljungbox(e**2, lags=[10])
    assert out["ljungbox_squared"][1] == pytest.approx(lb2["lb_pvalue"].iloc[0])
    assert out["arch_lm"][1] == pytest.approx(het_arch(e, nlags=10)[1])
    assert out["breusch_pagan"][1] == pytest.approx(het_breuschpagan(e, X)[1])
    assert out["cusum"][1] == pytest.approx(breaks_cusumolsresid(e, ddof=3)[1])
    assert "durbin_watson" in out and "white" in out


def test_standardized_residuals_have_no_durbin_watson_and_no_cusum():
    from timecopilot.evaluation import measures

    out = measures.residual_tests(
        np.random.default_rng(1).normal(size=200), standardized=True
    )
    assert set(out) == {"ljungbox", "ljungbox_squared", "arch_lm", "jarque_bera"}


def test_estimate_adds_residual_tests_and_their_plot():
    import matplotlib

    matplotlib.use("Agg")
    from timecopilot.agent import TimeCopilot

    res = TimeCopilot(llm="test").estimate(
        _returns(), target="variance", models=["GARCH"]
    )
    diag = res.table[res.table["kind"] == "diagnostic"]
    assert {"ljungbox", "arch_lm", "jarque_bera"} <= set(diag["term"])
    assert "residual tests: " in res.text and "no ARCH effect" in res.text
    fig = res.plot_residuals("GARCH")
    assert len(fig.axes) == 3


def test_error_tests_match_a_hac_regression():
    import statsmodels.api as sm

    from timecopilot.evaluation import measures

    rng = np.random.default_rng(4)
    f = rng.normal(size=200)
    y = 0.3 + f + rng.normal(size=200)
    out = measures.error_tests(y, f, h=3)
    hac = sm.OLS(y - f, np.ones(200)).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    assert out["bias_pvalue"] == pytest.approx(hac.pvalues[0])
    assert out["mincer_zarnowitz_pvalue"] < 0.05
    assert np.isnan(measures.error_tests(y, np.zeros(200))["mincer_zarnowitz_pvalue"])


def test_variance_error_tests_see_a_wrong_scale():
    from timecopilot.evaluation import measures

    r = np.random.default_rng(5).normal(size=500)
    good = measures.variance_error_tests(r, np.ones(500))
    bad = measures.variance_error_tests(r, np.full(500, 2.0))
    assert good["z2_mean_pvalue"] > 0.05 > bad["z2_mean_pvalue"]


def test_error_text_covers_every_model():
    from timecopilot.evaluation import mean, variance

    rng = np.random.default_rng(6)
    y = rng.normal(size=60)
    cv = pd.DataFrame({"y": y, "A": y + 0.1, "B": rng.normal(size=60), "scale": 1.0})
    text = mean.error_text(cv, ["A", "B"], h=1)
    assert "Mincer-Zarnowitz" in text and "\n" in text
    assert {"A", "B"} <= set(text.split())
    vtext = variance.error_text(cv.assign(A=1.0, B=2.0), ["A", "B"])
    assert "r^2/variance" in vtext and {"A", "B"} <= set(vtext.split())
