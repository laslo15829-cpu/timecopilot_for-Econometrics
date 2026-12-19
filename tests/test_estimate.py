"""The estimation task (TimeCopilot.estimate), the exogenous tag, and the
Toda-Yamamoto Granger test."""

import inspect
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from arch import arch_model
from pydantic_ai.models.test import TestModel
from statsmodels.tsa.api import VAR as SMVAR
from statsmodels.tsa.ardl import ARDL as SMARDL

from timecopilot.agent import DEFAULT_MODELS, DEFAULT_VARIANCE_MODELS, TimeCopilot
from timecopilot.evaluation import estimation, measures
from timecopilot.models import foundation
from timecopilot.models.econometrics import (
    ARDL,
    SARIMAX,
    VAR,
    VECM,
    UnobservedComponentsX,
)
from timecopilot.models.ml import AutoRidge
from timecopilot.models.stats import GARCH, AutoARIMA
from timecopilot.models.utils.forecaster import INFERENCE_COLUMNS, Forecaster

N = 160
BETA = 3.0


def _regression(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=N)
    ds = pd.date_range("2000-01-01", periods=N, freq="MS")
    y = 5 + BETA * x + rng.normal(size=N)
    return pd.DataFrame({"unique_id": "a", "ds": ds, "y": y, "x": x})


def _pair(seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(N, 2))
    Y = np.zeros((N, 2))
    for t in range(1, N):
        Y[t] = [0.5 * Y[t - 1, 0] + 0.4 * Y[t - 1, 1], 0.5 * Y[t - 1, 1]] + e[t]
    ds = pd.date_range("2000-01-01", periods=N, freq="MS")
    return pd.concat(
        [
            pd.DataFrame({"unique_id": u, "ds": ds, "y": Y[:, k]})
            for k, u in enumerate("ab")
        ],
        ignore_index=True,
    )


def _returns(seed=0, n=800):
    rng = np.random.default_rng(seed)
    ds = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"unique_id": "r", "ds": ds, "y": rng.standard_t(6, n)})


# --- exogenous tag -----------------------------------------------------------


def test_exogenous_tag_drives_supports_native_futr_exog():
    for model in DEFAULT_MODELS + DEFAULT_VARIANCE_MODELS:
        # a wrapper (BoxCox, Interpolated) takes the tag of the model it wraps
        assert model.supports_native_futr_exog() == model.exogenous, model.alias
    assert AutoARIMA.exogenous and SARIMAX.exogenous and VAR.exogenous
    assert not GARCH.exogenous and not AutoRidge.exogenous


@pytest.mark.parametrize(
    "name", ["TimesFM", "Timestral", "TimeGPT", "CIProto", "Simons"]
)
def test_tagged_foundation_models_agree_with_foundationforecast(name):
    cls = getattr(foundation, name)
    parent = next(c for c in cls.__mro__[1:] if "supports_native_futr_exog" in vars(c))
    assert cls.exogenous
    assert parent.supports_native_futr_exog(object.__new__(cls)) is True


def test_no_model_overrides_the_method():
    """Every model answers supports_native_futr_exog from its `exogenous` tag.
    FixedSpecification sets the tag from the statsforecast model it holds
    (ARIMA takes regressors), so that a wrapper that copies the tag (BoxCox,
    Interpolated) says the same thing as the model it wraps."""
    import timecopilot.models.econometrics as econ
    import timecopilot.models.ml as ml
    import timecopilot.models.stats as st

    owners = {
        name
        for module in (econ, ml, st)
        for name, cls in inspect.getmembers(module, inspect.isclass)
        if cls.__module__ == module.__name__
        and "supports_native_futr_exog" in vars(cls)
    }
    assert owners == set()


# --- Toda-Yamamoto -----------------------------------------------------------


def test_toda_yamamoto_matches_the_var_in_levels_and_detects_a_cause():
    rng = np.random.default_rng(1)
    x = rng.normal(size=300).cumsum()
    y = np.zeros(300)
    for t in range(2, 300):
        y[t] = y[t - 1] + 0.5 * (x[t - 1] - x[t - 2]) + rng.normal()
    p, lags, d_max = measures.toda_yamamoto_pvalue(y, x)
    assert p < 0.01 and d_max == 1 and lags >= 1
    # the equation of y is the first equation of statsmodels' VAR in levels
    res = SMVAR(np.column_stack([y, x])).fit(lags + d_max, trend="c")
    frame = pd.DataFrame({"y": y, "x": x})
    lagged = pd.concat(
        {
            f"{c}_L{i}": frame[c].shift(i)
            for c in ("y", "x")
            for i in range(1, lags + d_max + 1)
        },
        axis=1,
    ).dropna()
    ols = sm.OLS(frame["y"].loc[lagged.index], sm.add_constant(lagged)).fit()
    for i in range(1, lags + d_max + 1):
        assert ols.params[f"x_L{i}"] == pytest.approx(res.params[2 * i, 0])


def test_toda_yamamoto_does_not_reject_independent_walks():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(2, 300)).cumsum(axis=1)
    p, _, d_max = measures.toda_yamamoto_pvalue(a, b)
    assert p > 0.05 and d_max == 1


def test_integration_order():
    rng = np.random.default_rng(3)
    e = rng.normal(size=400)
    assert measures.integration_order(e) == 0
    assert measures.integration_order(e.cumsum()) == 1
    assert measures.integration_order(e.cumsum().cumsum()) == 2


def test_granger_lines_give_both_tests():
    df = _pair()
    text = measures.granger_pairs(df)
    assert text.count("Toda-Yamamoto p=") == 2
    assert "first differences" in text or "levels" in text


# --- estimation --------------------------------------------------------------


def test_econometric_estimate_matches_statsmodels():
    df = _regression()
    table = ARDL().estimate(df, h=6, freq="MS")
    assert list(table.columns) == INFERENCE_COLUMNS
    fixed = ARDL().fixed_specification(df["y"].to_numpy(), "MS", df[["x"]].to_numpy())
    spec = fixed.specification
    assert spec is not None
    ref = SMARDL(
        df["y"].to_numpy(),
        spec["lags"],
        df[["x"]].to_numpy(),
        spec["order"],
        trend="c",
    ).fit()
    coef = table[table["kind"] == "coefficient"].set_index("term")
    np.testing.assert_allclose(coef["estimate"], ref.params)
    np.testing.assert_allclose(coef["std_error"], ref.bse)
    np.testing.assert_allclose(coef["pvalue"], ref.pvalues)
    stat = table[table["kind"] == "statistic"].set_index("term")["estimate"]
    assert stat["aic"] == pytest.approx(ref.aic)
    assert stat["nobs"] == ref.nobs


def test_regressor_is_contemporaneous_in_estimation():
    """Nothing is forecast: x enters as given (no lag by h), so its effect is
    recovered."""
    table = SARIMAX().estimate(_regression(), h=6, freq="MS")
    x = table[table["term"] == "x"].iloc[0]
    assert abs(x["estimate"] - BETA) < 0.3 and x["pvalue"] < 0.01


def test_multivariate_estimate_matches_statsmodels_var():
    df = _pair()
    table = VAR().estimate(df, h=6, freq="MS")
    wide = df.pivot(index="ds", columns="unique_id", values="y")
    spec = VAR().fixed_specification(wide, "MS").specification
    assert spec is not None
    lags = spec["lags"]
    ref = SMVAR(wide).fit(lags, trend="c")
    coef = table[table["kind"] == "coefficient"].set_index("term")["estimate"]
    assert coef["a: L1.b"] == pytest.approx(ref.params.loc["L1.b", "a"])


def test_variance_estimate_matches_arch():
    df = _returns()
    table = GARCH().estimate(df, h=1, freq="B")
    assert table is not None
    coef = table[table["kind"] == "coefficient"].set_index("term")
    ref: Any = arch_model(df["y"].to_numpy(), mean="Zero", dist="t").fit(disp="off")
    for term in ("omega", "alpha[1]", "beta[1]"):
        assert coef.loc[term, "estimate"] == pytest.approx(ref.params[term], rel=1e-3)
        assert coef.loc[term, "std_error"] == pytest.approx(ref.std_err[term], rel=1e-2)


def test_ml_importance_has_no_pvalue():
    table = AutoRidge(num_samples=2).estimate(
        _regression()[["unique_id", "ds", "y"]], h=6, freq="MS"
    )
    assert set(table["kind"]) == {"importance"}
    assert table["pvalue"].isna().all()


def test_models_without_inference_are_named():
    table, notes, _ = estimation.estimate_models(
        _regression(), 6, "MS", [AutoARIMA(), ARDL(), VAR()]
    )
    assert set(table["model"]) == {"ARDL"}
    assert any(n.startswith("VAR left out") for n in notes)
    assert any("No inference: AutoARIMA" in n for n in notes)


def test_base_forecaster_gives_no_inference():
    assert Forecaster.estimate(AutoARIMA(), _regression(), h=6) is None


def test_estimate_end_to_end_mean_and_variance():
    tc = TimeCopilot(llm=TestModel())
    res = tc.estimate(_regression(), models=["SARIMAX", "ARDL", "AutoARIMA"])
    assert res.target == "mean"
    assert "x = " in res.text and "No inference: AutoARIMA" in res.text
    fig = res.plot()
    assert len(fig.axes) == 2
    var = tc.estimate(_returns(), target="variance", models=["GARCH", "EWMA"])
    assert set(var.table["model"]) == {"GARCH"}
    assert "persistence=" in var.text
    assert len(var.plot().axes) == 1
    with pytest.raises(ValueError, match="Unknown models"):
        tc.estimate(_regression(), models=["NotAModel"])


def test_every_number_of_the_text_is_in_the_table():
    tc = TimeCopilot(llm=TestModel())
    res = tc.estimate(_regression(), models=["ARDL"])
    coef = res.table[res.table["kind"] == "coefficient"]
    for row in coef.itertuples():
        assert f"{row.term} = {row.estimate:.4g}" in res.text


def test_no_estimate_at_all_gives_an_empty_table_and_the_notes():
    table, notes, _ = estimation.estimate_models(_regression(), 1, "MS", [AutoARIMA()])
    assert table.empty and list(table.columns) == ["model", *INFERENCE_COLUMNS]
    assert "No inference: AutoARIMA" in estimation.text(table, notes)


def test_regressors_keep_their_column_names():
    """statsmodels names regressors by position (x1, beta.x1, x0.L0): the
    table uses the column names instead."""
    df = _regression()
    for model, prefix in [(SARIMAX(), ""), (UnobservedComponentsX(), "beta.")]:
        terms = set(model.estimate(df, h=6, freq="MS")["term"])
        assert f"{prefix}x" in terms and f"{prefix}x1" not in terms
    terms = set(ARDL().estimate(df, h=6, freq="MS")["term"])
    assert not any(t.startswith("x0.") for t in terms)
    assert any(t.startswith("x.L") for t in terms)


def test_ardl_long_run_multiplier_matches_statsmodels_uecm():
    from statsmodels.tsa.ardl import UECM

    df = _regression()
    model = ARDL()
    model.specification = {"lags": 1, "order": {0: 1}}
    table = model.estimate(df, h=6, freq="MS")
    ref = SMARDL(df["y"].to_numpy(), 1, df[["x"]].to_numpy(), {0: 1}, trend="c")
    uecm = UECM.from_ardl(ref).fit()
    row = table[table["term"] == "long_run.x"].iloc[0]
    assert row["estimate"] == pytest.approx(-uecm.ci_params[2])
    assert row["std_error"] == pytest.approx(uecm.ci_bse[2])
    # a regressor without lag: statsmodels' UECM does not apply, none given
    model.specification = {"lags": 1, "order": {0: 0}}
    table = model.estimate(df, h=6, freq="MS")
    assert not table["term"].str.startswith("long_run.").any()


def test_robust_pvalues_are_diagnostic_rows():
    df = _regression()
    table = SARIMAX().estimate(df, h=6, freq="MS")
    robust = table[table["term"] == "x: robust"].iloc[0]
    assert robust["kind"] == "diagnostic" and 0 <= robust["pvalue"] <= 1
    table = ARDL().estimate(df, h=6, freq="MS")
    assert (table["term"].str.endswith(": robust")).sum() >= 2


def test_vecm_reports_constant_and_cointegrating_vector():
    rng = np.random.default_rng(0)
    x = rng.normal(size=N).cumsum()
    ds = pd.date_range("2000-01-01", periods=N, freq="MS")
    df = pd.concat(
        [
            pd.DataFrame({"unique_id": "a", "ds": ds, "y": x + rng.normal(size=N)}),
            pd.DataFrame({"unique_id": "b", "ds": ds, "y": x}),
        ],
        ignore_index=True,
    )
    table = VECM().estimate(df, h=6, freq="MS")
    terms = set(table["term"])
    assert any(t.endswith(": const") for t in terms)
    assert any(t.startswith("ec1: beta.") for t in terms)


def test_academic_table_warns_that_aic_is_not_comparable_across_samples():
    df = _regression()
    table, _, _ = estimation.estimate_models(df, 6, "MS", [SARIMAX(), ARDL()])
    out = estimation.academic_table(table, df)
    assert "levels and in differences" in out.attrs["note"]
    assert "[" in out.loc["x", "SARIMAX"]
