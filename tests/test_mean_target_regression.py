"""Non-regression safety net for the current ("mean") forecasting path.

These tests freeze what TimeCopilot does today, before the "variance" target
is added: default models, prompts, agent tools, the order of tool calls, and
the dataframes returned by `analyze()`. They run offline: the LLM is a
scripted `FunctionModel` and only fast local statistical models are used.

If one of these tests fails, the "mean" behaviour changed. That must be a
deliberate decision: update the test (or the snapshot files in
`tests/snapshots/`) only when the change is intended.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from utilsforecast.data import generate_series

from timecopilot.agent import (
    DEFAULT_MODELS,
    FOUNDATION_MODELS,
    TSFEATURES,
    ForecastAgentOutput,
    TimeCopilot,
)
from timecopilot.forecaster import TimeCopilotForecaster
from timecopilot.models.stats import HistoricAverage, SeasonalNaive
from timecopilot.utils.experiment_handler import (
    ExperimentDataset,
    ExperimentDatasetParser,
)

SNAPSHOTS = Path(__file__).parent / "snapshots"

H = 7
FREQ = "D"
SEASONALITY = 7
CV_MODELS = ["SeasonalNaive", "HistoricAverage"]
SELECTED_MODEL = "HistoricAverage"  # lowest MASE on these series
FEATURES = ["acf_features", "unitroot_kpss"]

FINAL_OUTPUT: dict[str, Any] = {
    "tsfeatures_analysis": "features",
    "selected_model": SELECTED_MODEL,
    "model_details": "details",
    "model_comparison": "comparison",
    "is_better_than_seasonal_naive": True,
    "reason_for_selection": "reason",
    "forecast_analysis": "forecast",
    "anomaly_analysis": "anomalies",
    "user_query_response": None,
}

# The sequence the system prompt requires: features, cross-validation,
# forecast, anomalies, then the structured output.
SCRIPT = [
    ("tsfeatures_tool", {"features": FEATURES}),
    ("cross_validation_tool", {"models": CV_MODELS}),
    ("forecast_tool", {"model": SELECTED_MODEL}),
    ("detect_anomalies_tool", {"model": SELECTED_MODEL, "level": 95}),
]


def _series() -> pd.DataFrame:
    df = generate_series(n_series=2, freq=FREQ, min_length=80, max_length=80)
    df["unique_id"] = df["unique_id"].astype(str)
    return df


class ScriptedLLM:
    """Scripted LLM: calls the tools in `SCRIPT` order, then returns `outputs`.

    `outputs` is a list so that a test can make the first final answer fail
    the output validator and check that the agent retries.
    """

    def __init__(self, outputs: list[dict]):
        self.outputs = list(outputs)
        self.tool_calls: list[str] = []
        self.tool_returns: dict[str, str] = {}
        self.retry_prompts: list[str] = []
        self.final_calls = 0

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for message in messages:
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    self.tool_returns[part.tool_name] = str(part.content)
                text = None
                if isinstance(part, RetryPromptPart):
                    # The tool name and wrapping text of retry prompts vary
                    # across pydantic-ai versions: keep the raw text only.
                    text = f"{part.content} {part.model_response()}"
                elif (
                    isinstance(part, ToolReturnPart)
                    and part.tool_name == "final_result"
                ):
                    # Recent pydantic-ai versions send an output validator's
                    # retry back as the return of the final_result call.
                    text = str(part.content)
                if text is not None and text not in self.retry_prompts:
                    self.retry_prompts.append(text)
        step = len(self.tool_calls)
        if step < len(SCRIPT):
            name, args = SCRIPT[step]
            self.tool_calls.append(name)
            return ModelResponse(
                parts=[ToolCallPart(tool_name=name, args=json.dumps(args))]
            )
        self.final_calls += 1
        output = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        return ModelResponse(
            parts=[ToolCallPart(tool_name="final_result", args=json.dumps(output))]
        )


def _run(outputs: list[dict] | None = None, **agent_kwargs):
    script = ScriptedLLM(outputs or [FINAL_OUTPUT])
    tc = TimeCopilot(
        llm=FunctionModel(script.__call__),
        forecasters=[SeasonalNaive(), HistoricAverage()],
        **agent_kwargs,
    )
    df = _series()
    result = tc.analyze(df=df, h=H, freq=FREQ, seasonality=SEASONALITY)
    return tc, script, df, result


# --- Catalogue and configuration -------------------------------------------


def test_default_models_are_frozen():
    assert [m.alias for m in DEFAULT_MODELS] == [
        "ADIDA",
        "AutoARIMA",
        "AutoCES",
        "AutoETS",
        "CrostonClassic",
        "DynamicOptimizedTheta",
        "HistoricAverage",
        "IMAPA",
        "SeasonalNaive",
        "Theta",
        "ZeroModel",
        "Prophet",
        "MSTL",
        "AutoARIMABoxCox",
        "AutoETSBoxCox",
        "ThetaBoxCox",
        "SARIMAX",
        "ARDL",
        "UnobservedComponentsX",
        "VAR",
        "VECM",
        "DynamicFactor",
        "AutoLGBM",
        "AutoXGBoost",
        "AutoCatboost",
        "AutoRandomForest",
        "AutoLinearRegression",
        "AutoRidge",
        "AutoLasso",
        "AutoElasticNet",
        "AutoNHITS",
        "AutoNBEATS",
        "AutoPatchTST",
        "AutoTFT",
        "AutoDeepAR",
        *FOUNDATION_MODELS,
        "PanelFE",
        "IV2SLS",
        "OLSX",
        "DoubleMLPLR",
        "LinearDMLCATE",
    ]


def test_default_models_are_tagged_mean():
    assert all(m.supported_targets == frozenset({"mean"}) for m in DEFAULT_MODELS)


def test_seasonal_naive_is_always_added_as_benchmark():
    tc = TimeCopilot(llm="test", forecasters=[HistoricAverage()])
    assert list(tc.forecasters) == ["HistoricAverage", "SeasonalNaive"]


def test_tsfeatures_list_is_frozen():
    assert sorted(TSFEATURES) == sorted(
        [
            "acf_features",
            "arch_stat",
            "crossing_points",
            "entropy",
            "flat_spots",
            "heterogeneity",
            "holt_parameters",
            "lumpiness",
            "nonlinearity",
            "pacf_features",
            "stl_features",
            "stability",
            "hw_parameters",
            "unitroot_kpss",
            "unitroot_pp",
            "series_length",
            "hurst",
        ]
    )


def test_agent_tools_are_frozen():
    tc = TimeCopilot(llm="test")
    # pydantic-ai keeps the tools registered with @agent.tool here.
    assert list(tc.forecasting_agent._function_toolset.tools) == [
        "tsfeatures_tool",
        "variance_diagnostics_tool",
        "cross_validation_tool",
        "forecast_tool",
        "detect_anomalies_tool",
    ]
    assert list(tc.query_agent._function_toolset.tools) == ["plot_tool"]


def test_output_schema_is_frozen():
    assert list(ForecastAgentOutput.model_fields) == [
        "tsfeatures_analysis",
        "selected_model",
        "model_details",
        "model_comparison",
        "is_better_than_seasonal_naive",
        "reason_for_selection",
        "forecast_analysis",
        "anomaly_analysis",
        "user_query_response",
        "risk_analysis",
    ]


def test_system_prompt_matches_snapshot():
    tc = TimeCopilot(llm="test")
    expected = (SNAPSHOTS / "mean_system_prompt.txt").read_text()
    # the foundation models available depend on the Python version
    expected = expected.replace("<FOUNDATION_MODELS>", ", ".join(FOUNDATION_MODELS))
    assert tc.system_prompt == expected


def test_query_system_prompt_matches_snapshot():
    tc = TimeCopilot(llm="test")
    expected = (SNAPSHOTS / "mean_query_system_prompt.txt").read_text()
    assert tc.query_system_prompt == expected


# --- Dataset parameters ------------------------------------------------------


def test_dataset_defaults_without_query():
    # Today, daily data gets seasonality 1 and h = 2 * seasonality = 2.
    dataset = ExperimentDatasetParser(model="test").parse(_series())
    assert isinstance(dataset, ExperimentDataset)
    assert (dataset.freq, dataset.seasonality, dataset.h) == ("D", 1, 2)


def test_explicit_dataset_params_are_kept():
    dataset = ExperimentDatasetParser(model="test").parse(
        _series(), freq=FREQ, h=3, seasonality=5
    )
    assert (dataset.freq, dataset.seasonality, dataset.h) == ("D", 5, 3)


def test_evaluation_metric_is_mase():
    df = _series()
    dataset = ExperimentDataset(df=df, freq=FREQ, h=H, seasonality=SEASONALITY)
    cv = TimeCopilotForecaster(models=[SeasonalNaive()]).cross_validation(
        df=df, h=H, freq=FREQ
    )
    eval_df = dataset.evaluate_forecast_df(cv, models=["SeasonalNaive"])
    assert set(eval_df["metric"]) == {"mase"}


# --- End-to-end run with the scripted LLM -----------------------------------


def test_analyze_calls_the_four_tools_in_order():
    _, script, _, result = _run()
    assert script.tool_calls == [name for name, _ in SCRIPT]
    # PR 6, level 4: the fields with numbers are written by the code.
    factual = {
        "tsfeatures_analysis",
        "model_comparison",
        "reason_for_selection",
        "anomaly_analysis",
    }
    out = result.output.model_dump()
    expected = ForecastAgentOutput(**FINAL_OUTPUT).model_dump()
    assert {k: v for k, v in out.items() if k not in factual} == {
        k: v for k, v in expected.items() if k not in factual
    }
    assert out["model_comparison"].startswith("MASE (lower is better): ")
    assert out["reason_for_selection"].startswith(f"{SELECTED_MODEL} has a MASE of")
    assert "anomalies out of" in out["anomaly_analysis"]


def test_analyze_returns_the_expected_dataframes():
    tc, _, df, result = _run()

    expected_fcst = TimeCopilotForecaster(models=[HistoricAverage()]).forecast(
        df=df, h=H, freq=FREQ
    )
    pd.testing.assert_frame_equal(
        result.fcst_df.reset_index(drop=True),
        expected_fcst.reset_index(drop=True),
    )

    assert list(result.eval_df["metric"]) == ["mase"]
    assert set(CV_MODELS) <= set(result.eval_df.columns)
    assert tc.eval_forecasters == CV_MODELS

    assert result.features_df.index.name == "unique_id"
    assert sorted(result.features_df.index) == sorted(df["unique_id"].unique())

    assert f"{SELECTED_MODEL}-anomaly" in result.anomalies_df.columns
    assert result.anomalies_df[f"{SELECTED_MODEL}-anomaly"].dtype == bool
    assert result.report.startswith(f"# Forecast report: {SELECTED_MODEL}")


def test_cross_validation_scores_are_unchanged():
    _, _, df, result = _run()
    from timecopilot.evaluation import mean

    # Changed on purpose in PR 11: rolling windows, the last one kept out of
    # the comparison, MASE scaled on the history before the first window.
    dataset = ExperimentDataset(df=df, freq=FREQ, h=H, seasonality=SEASONALITY)
    models = [SeasonalNaive(), HistoricAverage()]
    n = mean.n_windows(dataset)
    cv = TimeCopilotForecaster(models=models).cross_validation(
        df=df, h=H, freq=FREQ, n_windows=n
    )
    cv = cv[cv["cutoff"] < cv["cutoff"].max()]
    expected = (
        mean.score(cv, mean.history(dataset), CV_MODELS, SEASONALITY)
        .groupby(["metric"], as_index=False)
        .mean(numeric_only=True)
    )
    pd.testing.assert_frame_equal(
        result.eval_df[["metric", *CV_MODELS]].reset_index(drop=True),
        expected[["metric", *CV_MODELS]].reset_index(drop=True),
    )


def test_tool_outputs_keep_their_text_format():
    _, script, _, _ = _run()
    assert script.tool_returns["cross_validation_tool"].startswith("SeasonalNaive: ")
    assert script.tool_returns["forecast_tool"].startswith(
        "these are the forecasted values in json format"
    )
    assert script.tool_returns["detect_anomalies_tool"].startswith(
        f"Anomaly detection completed using {SELECTED_MODEL} model."
    )


def test_validator_retries_when_the_choice_is_not_the_best():
    # The validator checks the choice against the scores (PR 6, level 3):
    # SeasonalNaive has a higher MASE and was not forecast, so the first
    # answer is rejected and the LLM is asked a second time.
    worse = {**FINAL_OUTPUT, "selected_model": "SeasonalNaive"}
    _, script, _, result = _run(outputs=[worse, FINAL_OUTPUT], retries=3)
    assert script.final_calls == 2
    assert result.output.selected_model == "HistoricAverage"
    assert result.output.is_better_than_seasonal_naive is True


def test_validator_computes_the_baseline_flag():
    # The LLM claims its model loses to SeasonalNaive: the code recomputes it.
    claim = {**FINAL_OUTPUT, "is_better_than_seasonal_naive": False}
    _, script, _, result = _run(outputs=[claim])
    assert script.final_calls == 1
    assert result.output.is_better_than_seasonal_naive is True
