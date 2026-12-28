"""Computing side of the TimeCopilot site, on Hugging Face (ZeroGPU).

Two endpoints, called by the site of `web/site` through gradio_client:

- `/run`: one analysis, from a question or from one line of Python;
- `/ask`: a follow-up question on an analysis already run.

The statistical models run on the CPU. Only the foundation models that the
visitor adds use the GPU, one call at a time (see `on_gpu`).
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import spaces  # isort: skip  # ZeroGPU: before anything that imports torch

import base64
import contextvars
import copy
import hmac
import io
import logging
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import gradio as gr
import matplotlib.pyplot as plt
import sources
from code_line import parse_line
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models import Model

from timecopilot import TimeCopilot
from timecopilot.agent import DEFAULT_MODELS, DEFAULT_VARIANCE_MODELS
from timecopilot.evaluation.targets import target_from_text
from timecopilot.models import foundation

logger = logging.getLogger("timecopilot.space")

PASSWORD = os.environ.get("SITE_PASSWORD", "")
KEPT_RUNS = 10
"""Analyses kept in memory for the follow-up questions."""
GPU_SECONDS = 60
"""GPU time asked for each call of a foundation model."""
FAST_VARIANCE = {"GARCH", "GJRGARCH", "TARCH", "EGARCH", "EWMA"}
"""Variance models compared by default: 2-3 min, against 10-15 min for all."""
GPU_MODELS = ("Chronos", "Moirai", "TiRex", "Toto")
"""Foundation models offered; each has its `...Vol` version for the variance."""

RUNS: OrderedDict[str, TimeCopilot] = OrderedDict()
WORKER = ThreadPoolExecutor(max_workers=1)
"""One analysis at a time, always in the same thread: the models of the default
lists are shared objects, and the LLM clients belong to one event loop."""


class Source(BaseModel):
    """The public series that a question is about."""

    symbol: str | None = Field(
        description="Yahoo Finance symbol of the index, share, currency pair or "
        "commodity named in the question (CAC 40: ^FCHI, EUR/USD: EURUSD=X). "
        "None if the question names none, or if you are not sure of the symbol."
    )
    years: int | None = Field(
        description="Years of history asked for; None if the question does not say."
    )
    target: Literal["mean", "variance"] = Field(
        description="variance if the question is about volatility, risk, VaR or "
        "the variance of returns; mean if it is about the level or the price."
    )


# ---------------------------------------------------------------- GPU


@spaces.GPU(duration=GPU_SECONDS)
def _call_on_gpu(model, method: str, args: tuple, kwargs: dict):
    return getattr(model, method)(*args, **kwargs)


def on_gpu(model):
    """The same model, whose computations run in a ZeroGPU call."""
    level = getattr(model, "base", model)  # a ...Vol model computes with its base
    original = copy.copy(level)
    for name in ("forecast", "cross_validation"):

        def call(*args, _name=name, **kwargs):
            return _call_on_gpu(original, _name, args, kwargs)

        setattr(level, name, call)
    return model


# ---------------------------------------------------------------- analysis


def build_llm(provider: str, name: str, key: str) -> Model:
    """The LLM, with the key given to its own client: never in the environment,
    which all the visitors share."""
    if not key:
        raise ValueError("An API key is needed: Gemini, OpenAI or Anthropic.")
    if provider == "google":
        from pydantic_ai.models.google import GoogleModel
        from pydantic_ai.providers.google import GoogleProvider

        return GoogleModel(name, provider=GoogleProvider(api_key=key))
    if provider == "openai":
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        return OpenAIChatModel(name, provider=OpenAIProvider(api_key=key))
    if provider == "anthropic":
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        return AnthropicModel(name, provider=AnthropicProvider(api_key=key))
    raise ValueError(f"Unknown LLM provider {provider!r}.")


def build_forecasters(all_variance: bool, gpu_models: list[str], asked: list[str]):
    """The models of the run: those always compared, plus those asked for by
    name. No other optional model: the LLM could otherwise add hours of
    computation."""
    models = [m for m in DEFAULT_MODELS if not m.optional or m.alias in asked]
    for m in DEFAULT_VARIANCE_MODELS:
        if m.alias in asked or (
            not m.optional and (all_variance or m.alias in FAST_VARIANCE)
        ):
            models.append(m)
    for name in gpu_models:
        if name not in GPU_MODELS:
            raise ValueError(f"Unknown foundation model {name!r}.")
        models += [
            on_gpu(getattr(foundation, name)()),
            on_gpu(getattr(foundation, f"{name}Vol")()),
        ]
    return models


def find_data(request: dict, llm: Model) -> tuple[Any, str, str, str | None]:
    """The series of a question. Never invented: from the file, from values or
    a link in the question, or from Yahoo Finance; else an error asks for them.

    Returns:
        The data, how they were found, the question, and the target (None: read
        from the question by the agent).
    """
    question = request["question"].strip()
    target = request.get("target") or None
    if request.get("csv"):
        return (
            *sources.read_csv(request["csv"], request.get("columns")),
            question,
            target,
        )
    if pasted := sources.pasted_in(question):
        table, question = pasted
        df, note = sources.read_csv(table)
        return df, f"Values pasted in the question: {note}", question, target
    if url := sources.link_in(question):
        return *sources.read_link(url), question.replace(url, "").strip(), target
    source = Agent(llm, output_type=Source).run_sync(question).output
    if not source.symbol:
        raise ValueError(
            "No data found for this question. Add a CSV file, paste the values "
            "(one date and one value per line), give an https link to a CSV, or "
            "name a listed index, share, currency or commodity."
        )
    target = target or target_from_text(question) or source.target
    df, note = sources.read_symbol(source.symbol, target, source.years)
    return df, note, question, target


def _png(figure) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode()


def _call_text(method: str, kwargs: dict) -> str:
    args = "".join(f", {k}={v!r}" for k, v in kwargs.items() if v is not None)
    return f"tc.{method}(df{args})"


def _keep(tc: TimeCopilot) -> str:
    run_id = uuid.uuid4().hex
    RUNS[run_id] = tc
    while len(RUNS) > KEPT_RUNS:
        RUNS.popitem(last=False)
    return run_id


def _run(request: dict) -> dict:
    start = time.perf_counter()
    key = request.get("api_key") or ""
    provider, name = request.get("provider") or "google", request.get("model") or ""
    given = None

    if request.get("line"):
        method, given, kwargs = parse_line(request["line"])
        llm = "test" if method == "estimate" else build_llm(provider, name, key)
        target = kwargs.get("target") or "mean"
        if given is None:
            if not request.get("csv"):
                raise ValueError("df is your CSV file: add it first.")
            df, note = sources.read_csv(request["csv"], request.get("columns"))
        elif "/" in given:
            df, note = sources.read_link(given)
        else:
            df, note = sources.read_symbol(given, target)
            kwargs.setdefault("freq", "B")
    else:
        if not (request.get("question") or "").strip():
            raise ValueError("Write a question or a line of Python.")
        method, llm = "analyze", build_llm(provider, name, key)
        df, note, question, target = find_data(request, llm)
        kwargs = {
            "h": request.get("h") or None,
            "freq": request.get("freq")
            or ("B" if note.startswith("Yahoo Finance") else None),
            "target": target,
            "query": question or None,
        }

    gpu_models = request.get("gpu_models") or []
    everything = bool(request.get("all_variance")) or method == "estimate"
    forecasters = build_forecasters(everything, gpu_models, kwargs.get("models") or [])
    # the budget runs the optional models in new processes, where ZeroGPU does
    # not work; without it they run here (build_forecasters limits them)
    tc = TimeCopilot(llm=llm, forecasters=forecasters, time_budget=float("inf"))
    answer: dict[str, Any] = {
        "data_note": note,
        "code": _call_text(method, kwargs),
        "run_id": None,
    }
    if method == "estimate":
        result = tc.estimate(df, **kwargs)
        table = result.academic_table()
        answer |= {
            "answer": None,
            "report": f"```text\n{table.to_string()}\n```\n\n{result.text}",
            "figure": _png(result.plot()),
            "tables": {
                "estimates.csv": result.table.to_csv(index=False),
                "academic_table.csv": table.to_csv(),
            },
        }
    else:
        if gpu_models:
            asked = ", ".join(gpu_models)
            kwargs["query"] = (
                f"{kwargs.get('query') or ''}\nAlso compare these models "
                f"(or their ...Vol versions): {asked}."
            ).strip()
        result = getattr(tc, method)(df, plot=False, **kwargs)
        answer |= {
            "answer": result.output.user_query_response,
            "report": result.report,
            "figure": _png(result.plot()),
            "tables": {
                "forecast.csv": result.fcst_df.to_csv(index=False),
                "comparison.csv": result.eval_df.to_csv(index=False),
            },
            "run_id": _keep(tc),
        }
    return answer | {"seconds": round(time.perf_counter() - start)}


def _ask(request: dict) -> dict:
    tc = RUNS.get(request.get("run_id") or "")
    if tc is None:
        raise ValueError("This analysis is no longer in memory: run it again.")
    if not (question := (request.get("question") or "").strip()):
        raise ValueError("Write a question.")
    return {"answer": tc.query(question).output}


# ---------------------------------------------------------------- endpoints


def _answer(work, request: dict) -> dict:
    """Check the password, then run `work` in the worker thread. Errors come
    back as text: the visitor reads them, without the key they may quote."""
    if not PASSWORD:
        return {"error": "The secret SITE_PASSWORD is missing on the Space."}
    given = str(request.get("password") or "")
    if not hmac.compare_digest(given.encode(), PASSWORD.encode()):
        return {"error": "Wrong password between the site and the Space."}
    try:
        # the context carries the identity that ZeroGPU charges the GPU to
        context = contextvars.copy_context()
        return WORKER.submit(context.run, work, request).result()
    except ValueError as error:
        message = str(error)
    except Exception as error:
        # the type only: a traceback could quote the visitor's key or data
        logger.error("analysis failed: %s", type(error).__name__)
        message = f"The analysis failed ({type(error).__name__}): {error}"
    if key := request.get("api_key"):
        message = message.replace(key, "***")
    return {"error": message[:2000]}


def run(request: dict) -> dict:
    return _answer(_run, request)


def ask(request: dict) -> dict:
    return _answer(_ask, request)


with gr.Blocks(title="TimeCopilot for Econometrics") as demo:
    gr.Markdown(
        "This Space computes for the TimeCopilot for Econometrics site. "
        "It has no interface of its own."
    )
    gr.api(run, api_name="run", concurrency_limit=1, concurrency_id="models")
    gr.api(ask, api_name="ask", concurrency_limit=1, concurrency_id="models")

if __name__ == "__main__":
    demo.queue(max_size=10).launch(ssr_mode=False)
