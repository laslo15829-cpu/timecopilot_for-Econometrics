"""End-to-end test of the variance target, with a scripted (offline) LLM."""

import json
import sys
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from timecopilot.agent import DEFAULT_VARIANCE_MODELS, TimeCopilot
from timecopilot.models.stats import EWMA, GARCH, ThetaVol

sys.path.insert(0, str(Path(__file__).parent / "models"))
from test_garch import _returns  # noqa: E402


def _small_zoo():
    return [GARCH(), EWMA(), ThetaVol()]


SCRIPT = [
    ("variance_diagnostics_tool", {}),
    ("cross_validation_tool", {"models": ["GARCH"]}),  # EWMA added by the tool
    ("forecast_tool", {"model": "GARCH"}),
    ("detect_anomalies_tool", {"model": "GARCH", "level": 99}),
]
FINAL_OUTPUT = {
    "tsfeatures_analysis": "-",
    "selected_model": "GARCH",
    "model_details": "-",
    "model_comparison": "-",
    "is_better_than_seasonal_naive": True,
    "reason_for_selection": "-",
    "forecast_analysis": "-",
    "anomaly_analysis": "-",
    "user_query_response": None,
}


def _scripted_llm():
    calls: dict[str, Any] = {"step": 0, "returns": {}, "prompt": ""}

    def llm(messages, info):
        for message in messages:
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    calls["returns"][part.tool_name] = str(part.content)
                if getattr(part, "part_kind", "") == "user-prompt":
                    calls["prompt"] = str(part.content)
        step = calls["step"]
        calls["step"] += 1
        name, args = (
            SCRIPT[step] if step < len(SCRIPT) else ("final_result", FINAL_OUTPUT)
        )
        return ModelResponse(
            parts=[ToolCallPart(tool_name=name, args=json.dumps(args))]
        )

    return llm, calls


def test_analyze_with_variance_target():
    llm, calls = _scripted_llm()
    tc = TimeCopilot(llm=FunctionModel(llm))
    # every variance model of the zoo is a default candidate
    assert set(tc.models_by_target["variance"]) == {
        m.alias for m in DEFAULT_VARIANCE_MODELS
    }
    assert {"GARCH", "StochVol", "AutoLGBMVol", "AutoNHITSVol", "ChronosVol"} <= set(
        tc.models_by_target["variance"]
    )
    assert "GARCH" not in tc.forecasters
    # a small zoo keeps the test fast: the comparison of the 18 models that are
    # always compared takes minutes
    tc = TimeCopilot(llm=FunctionModel(llm), forecasters=_small_zoo())
    result = tc.analyze(df=_returns(), h=5, freq="D", target="variance")
    # ThetaVol is not optional: compared although the LLM named only GARCH
    assert "ThetaVol" in result.eval_df.columns
    assert tc.dataset.target == "variance"
    assert result.eval_df["metric"].tolist() == ["qlike"]
    # the scripted LLM keeps GARCH; when it is not the lowest QLIKE, the code
    # selects the lowest on the last try
    scores = result.eval_df.drop(columns="metric").iloc[0]
    m = result.output.selected_model
    assert m == scores.idxmin()
    assert list(result.fcst_df.columns) == [
        "unique_id",
        "ds",
        m,
        f"{m}-mean",  # PR 11: forecast mean of the returns (0 for GARCH)
        f"{m}-sigma",
        f"{m}-VaR-99",
        f"{m}-ES-99",
    ]
    assert result.fits
    assert result.output.model_comparison.startswith("QLIKE (lower is better)")
    assert "QLIKE of 250 one-day-ahead" in result.output.model_comparison
    assert "Model Confidence Set" in result.output.model_comparison
    assert "Model Confidence Set" in calls["returns"]["cross_validation_tool"]
    assert "EWMA" in calls["returns"]["cross_validation_tool"]
    assert result.output.reason_for_selection is not None
    assert f"{m} has a QLIKE of" in result.output.reason_for_selection
    if m != "GARCH":
        assert result.output.reason_for_selection.startswith(
            f"Model selected by the code: {m}"
        )
    assert result.cv_df is not None
    assert len(result.cv_df) == 250
    assert result.output.risk_analysis is not None
    assert result.output.risk_analysis.startswith("Fitted parameters:")
    assert "arch_lm_pvalue=" in result.output.tsfeatures_analysis
    assert "kpss_pvalue=" in result.output.tsfeatures_analysis
    assert result.output.anomaly_analysis.startswith(f"VaR 99% backtest of {m}")
    assert "Kupiec p=" in result.output.anomaly_analysis
    assert result.anomalies_df is not None
    assert len(result.anomalies_df) == 250
    assert "Forecast target: VARIANCE" in calls["prompt"]
    assert "EWMA:" in calls["returns"]["cross_validation_tool"]
    assert f"# Volatility report: {m}" in result.report
    assert "## VaR backtest" in result.report


def test_async_analyze_and_forecast_with_variance_target():
    import asyncio

    from timecopilot.agent import AsyncTimeCopilot

    llm, calls = _scripted_llm()
    tc = AsyncTimeCopilot(llm=FunctionModel(llm), forecasters=_small_zoo())
    result = asyncio.run(tc.forecast(df=_returns(), h=5, freq="D", target="variance"))
    assert tc.dataset.target == "variance"
    assert result.eval_df["metric"].tolist() == ["qlike"]
    assert "Forecast target: VARIANCE" in calls["prompt"]


def test_var_backtest_level_is_the_forecast_level_whatever_the_llm_asks():
    """The LLM's level argument does not change the backtest: it checks the
    VaR given in the forecast (1 - ALPHA)."""
    from types import SimpleNamespace

    from timecopilot.evaluation import variance

    dataset = SimpleNamespace(df=_returns())
    _, text = variance.detect(dataset, EWMA(), 95)
    assert text.startswith(f"VaR {100 * (1 - variance.ALPHA):.0f}% backtest of EWMA")
