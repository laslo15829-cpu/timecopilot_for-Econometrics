import json

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from utilsforecast.data import generate_series

from timecopilot.agent import TimeCopilot
from timecopilot.models.stats import SeasonalNaive, ZeroModel

# The output validator refuses a final answer until cross_validation_tool
# and forecast_tool have run (PR 6), so the stub calls them first.
SCRIPT = [
    ("cross_validation_tool", {"models": ["SeasonalNaive", "ZeroModel"]}),
    # SeasonalNaive has the lowest MASE on these series: the validator
    # refuses another choice.
    ("forecast_tool", {"model": "SeasonalNaive"}),
]


def build_stub_llm(output: dict) -> FunctionModel:  # noqa: D401
    calls = {"step": 0}

    def _response_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # noqa: D401
        tools = {t.name for t in info.function_tools}
        if "cross_validation_tool" not in tools:
            # The query parser (an agent without tools) runs first on a query.
            return ModelResponse(
                parts=[ToolCallPart(tool_name="final_result", args=json.dumps(output))]
            )
        step = calls["step"]
        calls["step"] += 1
        name, args = SCRIPT[step] if step < len(SCRIPT) else ("final_result", output)
        return ModelResponse(
            parts=[ToolCallPart(tool_name=name, args=json.dumps(args))]
        )

    return FunctionModel(_response_fn)


@pytest.mark.parametrize("query", [None, "dummy"])
def test_forecast_returns_expected_output(query):
    df = generate_series(n_series=1, freq="D", min_length=30)
    df["unique_id"] = df["unique_id"].astype(str)
    expected_output = {
        "tsfeatures_analysis": "ok",
        "selected_model": "SeasonalNaive",
        "model_details": "details",
        "model_comparison": "cmp",
        "is_better_than_seasonal_naive": False,
        "reason_for_selection": "reason",
        "forecast_analysis": "analysis",
        "anomaly_analysis": "anomaly",
        "user_query_response": query,
    }
    tc = TimeCopilot(
        llm=build_stub_llm(expected_output),
        forecasters=[SeasonalNaive(), ZeroModel()],
    )
    tc.fcst_df = None
    tc.eval_df = None
    tc.features_df = None
    tc.anomalies_df = None
    result = tc.forecast(df=df, h=2, freq="D", seasonality=7, query=query)

    # The fields with numbers are rewritten by the code (factual text); the
    # choice and the answer to the query are the LLM's.
    assert result.output.selected_model == "SeasonalNaive"
    assert result.output.user_query_response == query
    assert "SeasonalNaive" in result.fcst_df.columns


def test_constructor_rejects_model_kwarg():
    with pytest.raises(ValueError):
        TimeCopilot(llm="test", model="something")
