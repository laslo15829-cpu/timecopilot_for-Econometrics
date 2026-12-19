"""Guards against values invented or reused by the LLM (mean and variance)."""

import sys
from pathlib import Path
from typing import Any

import pytest
from utilsforecast.data import generate_series

from timecopilot.agent import DROPPED_NOTE, TimeCopilot
from timecopilot.models.stats import SeasonalNaive

sys.path.insert(0, str(Path(__file__).parent))
import test_mean_target_regression as mean  # noqa: E402


def _series():
    df = generate_series(n_series=1, freq="D", min_length=80, max_length=80)
    df["unique_id"] = df["unique_id"].astype(str)
    return df


# --- Level 1: no table from a previous run ----------------------------------


def test_previous_run_tables_are_forgotten(monkeypatch):
    tc = TimeCopilot(llm="test", forecasters=[SeasonalNaive()])
    for name in tc._RUN_STATE:
        setattr(tc, name, "from the previous run")
    seen = {}

    def fake_run_sync(**kwargs):
        seen.update({name: getattr(tc, name) for name in tc._RUN_STATE})
        raise RuntimeError("stop after the reset")

    monkeypatch.setattr(tc.forecasting_agent, "run_sync", fake_run_sync)
    with pytest.raises(RuntimeError, match="stop after the reset"):
        tc.analyze(_series(), h=2, freq="D", seasonality=1, target="mean")
    assert seen and all(value is None for value in seen.values())


# --- Level 2: the baseline is always compared --------------------------------


def test_seasonal_naive_is_always_compared():
    mean.SCRIPT[1] = ("cross_validation_tool", {"models": ["HistoricAverage"]})
    try:
        _, script, _, result = mean._run()
    finally:
        mean.SCRIPT[1] = ("cross_validation_tool", {"models": mean.CV_MODELS})
    assert "SeasonalNaive" in result.eval_df.columns
    assert "SeasonalNaive" in script.tool_returns["cross_validation_tool"]


# --- Level 5: numbers in free text must come from the tools ------------------


def test_unsupported_numbers():
    from timecopilot.agent import _drop_sentences, _unsupported_numbers

    sources = "QLIKE: GARCH=0.763916, EWMA=0.803544; last 250 days; 2026-12-10"
    text = "GARCH 0.7639 beats EWMA 0.8035 over 250 days, from 2026-12-10."
    assert _unsupported_numbers(text, sources) == []
    assert _unsupported_numbers("EWMA baseline 0.8250.", sources) == ["0.8250"]
    cleaned = _drop_sentences("Kept 250. Invented 0.8250. Kept too.", ["0.8250"])
    assert cleaned == "Kept 250. Kept too."
    # the layout is kept: a list item with an invented number goes, not the lines
    text = "### 1. Backtest\n* Count: 4\n\n### 2. Rate\n* Rate: 9.9%\n### 3. End"
    assert _drop_sentences(text, ["9.9"]) == (
        "### 1. Backtest\n* Count: 4\n\n### 2. Rate\n### 3. End"
    )


def test_invented_number_triggers_a_retry():
    bad = {**mean.FINAL_OUTPUT, "forecast_analysis": "The EWMA QLIKE is 0.8250."}
    _, script, _, result = mean._run(outputs=[bad, mean.FINAL_OUTPUT], retries=3)
    assert script.final_calls == 2
    assert any("0.8250" in p for p in script.retry_prompts)
    assert result.output.forecast_analysis == mean.FINAL_OUTPUT["forecast_analysis"]


def test_invented_number_is_dropped_on_the_last_try():
    bad = {**mean.FINAL_OUTPUT, "forecast_analysis": "Flat. EWMA QLIKE is 0.8250."}
    _, _, _, result = mean._run(outputs=[bad])
    assert result.output.forecast_analysis == "Flat."


# --- Levels 6 and 7: follow-up questions ------------------------------------


def _variance_run():
    import test_variance_target as variance
    from pydantic_ai.models.function import FunctionModel

    llm, _ = variance._scripted_llm()
    # a small zoo keeps the tests fast (the full one takes minutes per run)
    tc = TimeCopilot(llm=FunctionModel(llm), forecasters=variance._small_zoo())
    tc.analyze(df=variance._returns(), h=5, freq="D", target="variance")
    return tc


def _selected(tc) -> str:
    """The model of the forecast: the LLM's choice, or the lowest score that
    the code put in its place on the last try."""
    return next(c[: -len("-sigma")] for c in tc.fcst_df if c.endswith("-sigma"))


def _ask(tc, answers):
    """Ask the query agent, with an LLM that gives `answers` in turn."""
    from pydantic_ai.messages import ModelResponse, SystemPromptPart, TextPart
    from pydantic_ai.models.function import FunctionModel

    seen: dict[str, Any] = {"calls": 0}

    def llm(messages, info):
        seen["prompt"] = "\n".join(
            str(p.content)
            for m in messages
            for p in m.parts
            if isinstance(p, SystemPromptPart)
        )
        text = answers[min(seen["calls"], len(answers) - 1)]
        seen["calls"] += 1
        return ModelResponse(parts=[TextPart(text)])

    result = tc.query_agent.run_sync(
        "Which model is best?", deps=tc.dataset, model=FunctionModel(llm)
    )
    return result.output, seen


def test_query_prompt_names_qlike_in_variance():
    tc = _variance_run()
    _, seen = _ask(tc, ["GARCH has the lowest QLIKE."])
    assert "eval_df holds QLIKE (lower is better), not MASE" in seen["prompt"]


def test_query_sees_the_model_confidence_set():
    # Gemini said the MCS was not computed and invented its numbers: the
    # comparison note (Diebold-Mariano, MCS) was not in the query context.
    tc = _variance_run()
    assert "MCS" in tc.compare_note
    _, seen = _ask(tc, ["The MCS keeps GARCH."])
    assert tc.compare_note in seen["prompt"]


def test_query_answer_with_an_invented_number_is_fixed():
    tc = _variance_run()
    best = _selected(tc)
    answer, seen = _ask(tc, [f"{best} is best. EWMA has a QLIKE of 0.8250."])
    assert seen["calls"] == 1  # the sentence is dropped, no retry
    assert answer == f"{best} is best." + DROPPED_NOTE.format(n=1)


def test_mislabelled_quantity_is_dropped_from_the_query_answer():
    """A variance quoted as a volatility (seen with Gemini on the CAC 40) has
    a real number under a wrong name: the label check removes the sentence;
    the same number called a variance stays."""
    from timecopilot.agent import MISLABELLED_NOTE

    tc = _variance_run()
    best = _selected(tc)
    var = tc.fcst_df[best].iloc[0]
    sigma = tc.fcst_df[f"{best}-sigma"].iloc[0]
    wrong = f"The volatility forecast of {best} is {var:.4f}."
    right = (
        f"The variance forecast of {best} is {var:.4f}, a volatility of {sigma:.4f}."
    )
    answer, _ = _ask(tc, [f"{best} is best. {wrong} {right}"])
    assert answer == f"{best} is best. {right}" + MISLABELLED_NOTE.format(n=1)


def test_label_check_reads_the_forecast_columns():
    import pandas as pd

    from timecopilot.evaluation.variance import mislabelled

    fcst = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2024-01-01", periods=2),
            "TARCH": [0.984274, 1.059806],
            "TARCH-mean": [0.0, 0.0],
            "TARCH-sigma": [0.992106, 1.029469],
            "TARCH-VaR-99": [2.550304, 2.646350],
            "TARCH-ES-99": [3.282729, 3.406357],
        }
    )
    text = (
        "The volatility ranges from 0.984 to 1.060. The sigma is 0.992. "
        "The 99% VaR is 2.55 and the ES 3.28. The VaR is 3.28. "
        "TARCH has a QLIKE of 0.7341."
    )
    assert mislabelled(text, fcst) == [
        "The volatility ranges from 0.984 to 1.060.",
        "The VaR is 3.28.",
    ]
    from timecopilot.evaluation import mean

    assert mean.mislabelled(text, fcst) == []


# --- Sources of the number guard ---------------------------------------------


def test_sources_leave_out_the_series_and_the_retry_messages():
    from types import SimpleNamespace

    from pydantic_ai.messages import (
        ModelRequest,
        SystemPromptPart,
        ToolReturnPart,
        UserPromptPart,
    )

    from timecopilot.agent import _sources, _transform_time_series_to_text

    df = _series()
    value = f"{df['y'].iloc[3]:.4f}"
    messages = [
        ModelRequest(
            parts=[
                SystemPromptPart(content=_transform_time_series_to_text(df)),
                SystemPromptPart(content="Use MASE."),
                UserPromptPart(content="Horizon 12."),
                ToolReturnPart(tool_name="cross_validation_tool", content="0.7639"),
                # recent pydantic-ai: the validator's retry message
                ToolReturnPart(tool_name="final_result", content="invented: 0.9999"),
            ]
        )
    ]
    sources = _sources(SimpleNamespace(messages=messages, deps=SimpleNamespace(df=df)))
    assert "0.7639" in sources and "Horizon 12." in sources
    assert "Use MASE." in sources
    assert "0.9999" not in sources and value not in sources


def test_query_answer_with_a_number_of_the_raw_series_is_fixed():
    tc = _variance_run()
    value = f"{tc.dataset.df['y'].iloc[10]:.6f}"
    best = _selected(tc)
    answer, _ = _ask(tc, [f"{best} is best. Its persistence is {value}."])
    assert answer == f"{best} is best." + DROPPED_NOTE.format(n=1)


def test_target_note_opens_the_report(monkeypatch):
    import test_variance_target as variance
    from pydantic_ai.models.function import FunctionModel

    from timecopilot.utils.experiment_handler import ExperimentDatasetParser

    note = "Target 'variance' taken from the target argument, but ..."
    monkeypatch.setattr(
        ExperimentDatasetParser,
        "_resolve_target",
        staticmethod(lambda explicit, query, llm: ("variance", note)),
    )
    llm, _ = variance._scripted_llm()
    tc = TimeCopilot(llm=FunctionModel(llm), forecasters=variance._small_zoo())
    result = tc.analyze(df=variance._returns(), h=5, freq="D", target="variance")
    assert result.report.startswith(f"> {note}\n\n")


# --- Econometric output: coefficients, Granger, multivariate -----------------


def _econometric_run(analysis: str):
    """A run with a regressor and two series, where the LLM writes
    `analysis` as its forecast analysis (no retry: an unsupported sentence is
    dropped)."""
    import numpy as np
    import pandas as pd
    from pydantic_ai.models.function import FunctionModel

    from timecopilot.models.econometrics import SARIMAX

    rng = np.random.default_rng(2)
    n = 96
    dates = pd.date_range("2000-01-01", periods=n, freq="MS")
    x = rng.normal(size=n)
    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": uid,
                    "ds": dates,
                    "y": 10 + 3 * x + rng.normal(size=n).cumsum() * 0.3,
                    "x": x,
                }
            )
            for uid in ("a", "b")
        ],
        ignore_index=True,
    )
    script = [
        ("tsfeatures_tool", {"features": mean.FEATURES}),
        ("cross_validation_tool", {"models": ["SeasonalNaive", "SARIMAX"]}),
        ("forecast_tool", {"model": "SARIMAX"}),
        ("detect_anomalies_tool", {"model": "SARIMAX", "level": 95}),
    ]
    output = {
        **mean.FINAL_OUTPUT,
        "selected_model": "SARIMAX",
        "forecast_analysis": analysis,
    }
    saved = list(mean.SCRIPT)
    mean.SCRIPT[:] = script
    try:
        sarimax = SARIMAX()
        tc = TimeCopilot(
            llm=FunctionModel(mean.ScriptedLLM([output]).__call__),
            # without VAR, which can score lower: the LLM's choice (SARIMAX)
            # must be the lowest score, or the code replaces it on the last try
            forecasters=[SeasonalNaive(), sarimax],
            retries=1,
        )
        result = tc.analyze(df=df, h=6, freq="MS", seasonality=12)
    finally:
        mean.SCRIPT[:] = saved
    return sarimax, result


def test_coefficients_written_by_the_code_can_be_quoted():
    sarimax, _ = _econometric_run("Placeholder.")
    beta = sarimax.fits_["a"].params["x"]
    _, result = _econometric_run(f"The effect of x on a is {beta:.4g}.")
    assert f"{beta:.4g}" in result.output.forecast_analysis


@pytest.mark.parametrize(
    "invented",
    [
        "The effect of x on a is 4.271.",  # a coefficient
        "x Granger-causes y with p=0.0371.",  # a test result
        "The standard error of x is 0.0583.",  # an inference figure
    ],
)
def test_invented_econometric_figures_are_dropped(invented):
    _, result = _econometric_run(f"Kept. {invented}")
    assert result.output.forecast_analysis == "Kept."


# --- Numbers bound to what produced them; verdicts by rule ------------------


def test_decimal_must_be_bound_to_what_the_sentence_names():
    from timecopilot.guards import unsupported_numbers

    sources = (
        "QLIKE: GARCH=0.763916, EWMA=0.803544\n"
        "Diebold-Mariano GARCH vs EWMA: stat=-2.10, p-value=0.036"
    )
    # the right number under the right name
    assert unsupported_numbers("GARCH has a QLIKE of 0.7639.", sources) == []
    # a real number under the wrong name: 0.8035 is EWMA's, not GARCH's
    assert unsupported_numbers("GARCH scores 0.8035.", sources) == ["0.8035"]
    # a p-value quoted with what it tests
    assert unsupported_numbers("The p-value is 0.036.", sources) == []
    # a decimal found nowhere
    assert unsupported_numbers("Its weight is 0.05.", sources) == ["0.05"]


def test_numbers_in_words_are_checked():
    from timecopilot.guards import unsupported_numbers

    sources = "Compared models: GARCH, EWMA (2 models); level 99"
    assert unsupported_numbers("Two models were compared.", sources) == []
    assert unsupported_numbers("Seven models were compared.", sources) == ["Seven"]
    assert unsupported_numbers("GARCH weighs half of EWMA.", sources) == ["half"]


def test_dropped_number_is_matched_as_a_whole_token():
    from timecopilot.guards import drop_sentences

    text = "Kept 10.25 here. Dropped 0.5 here. Network is fine."
    assert drop_sentences(text, ["0.5"]) == "Kept 10.25 here. Network is fine."
    assert drop_sentences("Two networks. Kept.", ["two"]) == "Two networks. Kept."


def test_verdict_words_are_found():
    from timecopilot.guards import verdict_sentences

    text = "GARCH is selected. Its alpha is significant. The series is stationary."
    assert verdict_sentences(text) == [
        "Its alpha is significant.",
        "The series is stationary.",
    ]
    assert verdict_sentences("GARCH has the lowest QLIKE.") == []


def test_verdict_in_the_analysis_triggers_a_retry_then_is_dropped():
    bad = {
        **mean.FINAL_OUTPUT,
        "forecast_analysis": "Flat. The trend is significant.",
    }
    _, script, _, result = mean._run(outputs=[bad, mean.FINAL_OUTPUT], retries=3)
    assert any("states test results in words" in p for p in script.retry_prompts)
    assert result.output.forecast_analysis == mean.FINAL_OUTPUT["forecast_analysis"]
    _, _, _, result = mean._run(outputs=[bad])
    assert result.output.forecast_analysis == "Flat."


def test_test_results_are_stated_by_rule():
    from timecopilot.evaluation.measures import verdict

    assert verdict(0.01) == "H0 rejected at 5%"
    assert verdict(0.2) == "H0 not rejected at 5%"
    assert verdict(float("nan")) == ""
