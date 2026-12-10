"""Integration test of the variance target with a real LLM (Gemini).

Skipped unless GOOGLE_API_KEY is set. The model can be changed with
TIMECOPILOT_TEST_GEMINI_MODEL (default: gemini-3.8-flash).
"""

import os
import sys
from pathlib import Path

import pytest

from timecopilot.agent import TimeCopilot

sys.path.insert(0, str(Path(__file__).parent / "models"))
from test_garch import _returns  # noqa: E402

GEMINI_MODEL = os.environ.get("TIMECOPILOT_TEST_GEMINI_MODEL", "gemini-3.8-flash")

pytestmark = pytest.mark.skipif(
    not os.environ.get("GOOGLE_API_KEY"),
    reason="GOOGLE_API_KEY is not set",
)


def _gemini():
    from google import genai
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

    # Gemini API (AI Studio key), not Vertex AI.
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"], vertexai=False)
    return GoogleModel(GEMINI_MODEL, provider=GoogleProvider(client=client))


def test_analyze_variance_with_gemini():
    tc = TimeCopilot(llm=_gemini())
    result = tc.analyze(df=_returns(), h=5, freq="D", target="variance")
    selected = result.output.selected_model
    assert selected in tc.models_by_target["variance"]
    scores = result.eval_df.drop(columns="metric").iloc[0]
    assert result.eval_df["metric"].tolist() == ["qlike"]
    if "EWMA" in scores and selected != "EWMA":
        assert scores[selected] < scores["EWMA"]
    assert (result.fcst_df[selected] > 0).all()
