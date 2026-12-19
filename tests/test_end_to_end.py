"""End to end, from the input to the report, with a scripted (offline) LLM:
every figure checked here is written by the code."""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from timecopilot.agent import TimeCopilot
from timecopilot.models.econometrics import SARIMAX, VAR, VECM
from timecopilot.models.stats import (
    ARGARCH,
    EWMA,
    AutoARIMA,
    HistoricAverage,
    SeasonalNaive,
)

sys.path.insert(0, str(Path(__file__).parent / "models"))

H = 6
FINAL = {
    "tsfeatures_analysis": "-",
    "model_details": "-",
    "model_comparison": "-",
    "is_better_than_seasonal_naive": True,
    "reason_for_selection": "-",
    "forecast_analysis": "-",
    "anomaly_analysis": "-",
    "user_query_response": None,
}


def _llm(models, chosen, first_tool="tsfeatures_tool", first_args=None):
    """An LLM that calls the tools in the order of the system prompt, then
    returns its answer with `chosen` as the selected model."""
    script = [
        (first_tool, first_args if first_args is not None else {"features": []}),
        ("cross_validation_tool", {"models": models}),
        ("forecast_tool", {"model": chosen}),
        ("detect_anomalies_tool", {"model": chosen, "level": 95}),
        ("final_result", {**FINAL, "selected_model": chosen}),
    ]
    step = {"n": 0}

    def llm(messages, info):
        schema = (
            info.output_tools[0].parameters_json_schema if info.output_tools else {}
        )
        if "forecast_analysis" not in schema.get("properties", {}):
            # the parser's reading of the query: it names nothing
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args="{}")]
            )
        name, args = script[min(step["n"], len(script) - 1)]
        step["n"] += 1
        return ModelResponse(
            parts=[ToolCallPart(tool_name=name, args=json.dumps(args))]
        )

    return FunctionModel(llm)


def _monthly(n_series=1, exog=False, n=120, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    dates = pd.date_range("2000-01-01", periods=n, freq="MS")
    common = rng.normal(size=n).cumsum()
    frames = []
    for k in range(n_series):
        x = rng.normal(size=n)
        y = 100 + 0.3 * t + 8 * np.sin(2 * np.pi * t / 12) + common
        y = y + (3 * x if exog else 0) + rng.normal(0, 0.5, n)
        frame = pd.DataFrame({"unique_id": f"s{k}", "ds": dates, "y": y})
        if exog:
            frame["x"] = x
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _check_forecast(result, df, model):
    """h rows per series, on the h dates after the last date, all finite."""
    fc = result.fcst_df
    for uid, s in df.groupby("unique_id"):
        dates = fc.loc[fc["unique_id"] == uid, "ds"]
        expected = pd.date_range(s["ds"].max(), periods=H + 1, freq="MS")[1:]
        assert list(dates) == list(expected)
    assert np.isfinite(fc[model]).all()


# 1. One series, no regressor: the comparison and the score after the choice.
def test_one_series_without_regressors():
    df = _monthly()
    models = ["SeasonalNaive", "HistoricAverage", "AutoARIMA", "VAR"]
    tc = TimeCopilot(
        llm=_llm(models, "AutoARIMA"),
        forecasters=[SeasonalNaive(), HistoricAverage(), AutoARIMA(), VAR()],
    )
    result = tc.analyze(df, h=H, freq="MS", seasonality=12)
    assert set(result.eval_df.columns) >= {"SeasonalNaive", "AutoARIMA"}
    assert "VAR" not in result.eval_df.columns
    text = result.output.model_comparison
    for piece in (
        "MASE over 4 rolling window(s)",
        "Diebold-Mariano",
        "Model Confidence Set",
    ):
        assert piece in text
    assert "Left out: VAR" in text
    assert "AutoARIMA on the last window (not used to choose)" in result.report
    _check_forecast(result, df, "AutoARIMA")


# 2. A regressor without future values: lagged by h, with a warning.
def test_regressor_without_future_values_is_lagged():
    df = _monthly(exog=True)
    models = ["SeasonalNaive", "SARIMAX"]
    tc = TimeCopilot(
        llm=_llm(models, "SARIMAX"), forecasters=[SeasonalNaive(), SARIMAX()]
    )
    with pytest.warns(UserWarning, match=f"lagged by h={H}"):
        result = tc.analyze(df, h=H, freq="MS", seasonality=12)
    text = result.output.model_comparison
    assert f"lagged by h={H} periods" in text
    assert "Used by: SARIMAX; compared on y alone: SeasonalNaive" in text
    assert 'Granger causality (null: "x does not cause y")' in text
    _check_forecast(result, df, "SARIMAX")


# 3. A regressor with its future values: used as given; the effect is reported.
def test_regressor_with_future_values():
    df = _monthly(exog=True)
    train = df[df["ds"] <= df["ds"].max() - pd.DateOffset(months=H)]
    future = df[df["ds"] > train["ds"].max()][["unique_id", "ds", "x"]]
    models = ["SeasonalNaive", "SARIMAX"]
    sarimax = SARIMAX()
    tc = TimeCopilot(
        llm=_llm(models, "SARIMAX"), forecasters=[SeasonalNaive(), sarimax]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # no lag warning
        result = tc.analyze(train, h=H, freq="MS", seasonality=12, X_df=future)
    beta = sarimax.fits_["s0"].params["x"]
    assert abs(beta - 3) < 0.3
    assert "future values given by the user (X_df)" in result.output.model_comparison
    assert "x=" in result.output.model_details
    assert "## Estimated model" in result.report and "s.e." in result.report
    actual = df[df["ds"] > train["ds"].max()]["y"].to_numpy()
    assert np.abs(result.fcst_df["SARIMAX"].to_numpy() - actual).mean() < 3


# 4. A panel: the series are also modelled jointly, with Granger between them.
def test_panel_is_modelled_jointly():
    df = _monthly(n_series=2)
    models = ["SeasonalNaive", "VAR", "VECM"]
    tc = TimeCopilot(
        llm=_llm(models, "VECM"), forecasters=[SeasonalNaive(), VAR(), VECM()]
    )
    result = tc.analyze(df, h=H, freq="MS", seasonality=12)
    assert {"VAR", "VECM"} <= set(result.eval_df.columns)
    assert "Granger causality between the series" in result.output.model_comparison
    assert "coint_rank" in result.report
    _check_forecast(result, df, "VECM")


SEED = 0
"""Seed of _seeded_returns: ARGARCH 1.684 against EWMA 1.711 (QLIKE)."""


def _seeded_returns(n=1000):
    """GARCH(1,1) returns from a seeded generator (arch draws from an
    unseeded one of its own). On these returns ARGARCH has a lower QLIKE than
    EWMA, so the LLM's choice stands."""
    from arch import arch_model
    from arch.univariate import Normal

    sim = arch_model(None, mean="Zero", vol="GARCH", p=1, q=1)
    sim.distribution = Normal(seed=np.random.default_rng(SEED))
    y = sim.simulate([0.05, 0.08, 0.9], n, burn=200)["data"]
    ds = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame({"unique_id": "s1", "ds": ds, "y": y.to_numpy()})


# 5. The variance target: the mean of the returns enters VaR and ES.
def test_variance_target_with_a_mean_model():
    llm = _llm(["ARGARCH"], "ARGARCH", "variance_diagnostics_tool", {})
    tc = TimeCopilot(llm=llm, forecasters=[EWMA(), ARGARCH()])
    result = tc.analyze(_seeded_returns(), h=5, freq="D", target="variance")
    fc = result.fcst_df
    assert "ARGARCH-mean" in fc.columns
    assert result.eval_df["metric"].tolist() == ["qlike"]
    assert "p=" in result.report  # standard errors and p-values of the fit


# 6. A target named in the query that differs from the argument: a warning,
# and a note at the top of the report.
def test_conflicting_target_is_reported():
    df = _monthly()
    tc = TimeCopilot(
        llm=_llm(["SeasonalNaive"], "SeasonalNaive"), forecasters=[SeasonalNaive()]
    )
    with pytest.warns(UserWarning, match="Using 'mean'"):
        result = tc.analyze(
            df,
            h=H,
            freq="MS",
            seasonality=12,
            target="mean",
            query="forecast the volatility",
        )
    assert result.report.startswith("> Target 'mean' taken from")


# 7. Analysing again (a question that changes h) starts from the raw input:
# the regressor is not lagged twice.
def test_rerun_starts_from_the_raw_input():
    df = _monthly(exog=True)
    tc = TimeCopilot(
        llm=_llm(["SARIMAX"], "SARIMAX"), forecasters=[SeasonalNaive(), SARIMAX()]
    )
    with pytest.warns(UserWarning):
        tc.analyze(df, h=H, freq="MS", seasonality=12)
    first = len(tc.dataset.df)
    assert tc.dataset.input_df is not tc.dataset.df
    assert len(tc.dataset.input_df) == len(df) == first + H * df["unique_id"].nunique()


# 8. Bad inputs are refused before any model runs.
@pytest.mark.parametrize(
    "change, message",
    [
        (lambda df: df.assign(x=df["x"].astype(str)), "must be numeric"),
        (lambda df: df.drop(columns="x"), "no exogenous column"),
    ],
)
def test_bad_inputs_are_refused(change, message):
    df = _monthly(exog=True)
    future = (
        df.groupby("unique_id")
        .tail(H)
        .assign(ds=lambda d: d["ds"] + pd.DateOffset(months=H))[
            ["unique_id", "ds", "x"]
        ]
    )
    tc = TimeCopilot(
        llm=_llm(["SeasonalNaive"], "SeasonalNaive"), forecasters=[SeasonalNaive()]
    )
    with pytest.raises(ValueError, match=message):
        tc.analyze(change(df), h=H, freq="MS", seasonality=12, X_df=future)


# 9. The LLM keeps a model that is not the lowest score: on the last try the
#    code selects the best model itself and the report says so.
def test_last_try_selects_the_lowest_score_and_says_so():
    df = _monthly()
    models = ["SeasonalNaive", "HistoricAverage", "AutoARIMA"]
    tc = TimeCopilot(
        llm=_llm(models, "HistoricAverage"),
        forecasters=[SeasonalNaive(), HistoricAverage(), AutoARIMA()],
    )
    result = tc.analyze(df, h=H, freq="MS", seasonality=12)
    scores = result.eval_df.drop(columns="metric").iloc[0]
    best = scores.idxmin()
    assert best != "HistoricAverage"
    assert result.output.selected_model == best
    assert best in result.fcst_df.columns
    assert "HistoricAverage" not in result.fcst_df.columns
    note = f"Model selected by the code: {best}"
    assert result.report.startswith(f"> {note}")
    assert "The LLM proposed HistoricAverage" in result.output.reason_for_selection
    assert result.selection_note is not None
    assert result.selection_note.startswith(note)
