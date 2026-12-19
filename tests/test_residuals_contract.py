import numpy as np
import pandas as pd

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
    assert res.regressors is not None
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


def test_estimate_adds_residual_tests_and_their_plot():
    import matplotlib

    matplotlib.use("Agg")
    from timecopilot.agent import TimeCopilot

    res = TimeCopilot(llm="test").estimate(
        _returns(), target="variance", models=["GARCH"]
    )
    diag = res.table[res.table["kind"] == "diagnostic"]
    assert {"ljungbox", "arch_lm", "jarque_bera"} <= set(diag["term"])
    assert "tests: " in res.text and "no ARCH effect" in res.text
    fig = res.plot_residuals("GARCH")
    assert len(fig.axes) == 3
