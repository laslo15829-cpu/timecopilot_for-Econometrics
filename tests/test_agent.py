import json

import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from utilsforecast.data import generate_series

from timecopilot.agent import ForecastAgentOutput, TimeCopilot


def build_stub_llm(output: dict) -> FunctionModel:  # noqa: D401
    def _response_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # noqa: D401
        payload = json.dumps(output)
        return ModelResponse(
            parts=[ToolCallPart(tool_name="final_result", args=payload)]
        )

    return FunctionModel(_response_fn)


@pytest.mark.parametrize("query", [None, "dummy"])
def test_answer_without_the_tools_is_refused(query):
    """Upstream accepted the LLM's answer as it came. The fork's validator
    (PR 6) sends back an answer given before the comparison and the forecast
    were run, then fails: no report is built on numbers no tool computed."""
    df = generate_series(n_series=1, freq="D", min_length=30)
    answer = {
        "tsfeatures_analysis": "ok",
        "selected_model": "ZeroModel",
        "model_details": "details",
        "model_comparison": "cmp",
        "is_better_than_seasonal_naive": True,
        "reason_for_selection": "reason",
        "forecast_analysis": "analysis",
        "anomaly_analysis": "anomaly",
        "user_query_response": query,
    }
    tc = TimeCopilot(llm=build_stub_llm(answer))
    with pytest.raises(UnexpectedModelBehavior) as info:
        tc.forecast(df=df, h=2, freq="D", seasonality=7, query=query)
    assert "cross_validation_tool" in repr(info.value.__cause__)


def test_output_schema_is_unchanged():
    """The fields of the answer stay those of upstream."""
    assert set(ForecastAgentOutput.model_fields) >= {
        "tsfeatures_analysis",
        "selected_model",
        "model_details",
        "model_comparison",
        "is_better_than_seasonal_naive",
        "reason_for_selection",
        "forecast_analysis",
        "anomaly_analysis",
        "user_query_response",
    }


def test_constructor_rejects_model_kwarg():
    with pytest.raises(ValueError):
        TimeCopilot(llm="test", model="something")
