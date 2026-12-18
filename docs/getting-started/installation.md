# Installation

## From GitHub

The fork is not published on PyPI: `pip install timecopilot` installs upstream TimeCopilot, without the econometric layer. Install the fork from its repository:

=== "pip"

    ```bash
    pip install "git+https://github.com/laslo15829-cpu/timecopilot_for-Econometrics.git"
    ```

=== "uv"

    ```bash
    uv add "git+https://github.com/laslo15829-cpu/timecopilot_for-Econometrics.git"
    ```

=== "editable clone"

    ```bash
    git clone https://github.com/laslo15829-cpu/timecopilot_for-Econometrics.git
    cd timecopilot_for-Econometrics
    pip install -e .
    ```

## Python versions

| Python | Status |
|---|---|
| 3.13 | tested (the version of Google Colab) |
| 3.12 | supported |
| 3.10, 3.11 | supported, without the packages that need 3.12 |

Some dependencies are installed only on recent Pythons:

- `DoubleMLPLR` and `LinearDMLCATE` need DoubleML and EconML, and the marginal effects of `OLSX` need marginaleffects: Python 3.12 or later.
- A few foundation models have their own limits (for example Sundial runs below Python 3.13). `timecopilot.models.foundation` imports each one only where its package supports the running Python, and the default variance models skip the missing ones.

The econometric layer adds these dependencies to upstream TimeCopilot: `arch`, `dieboldmariano`, `vartests`, `ruptures`, `linearmodels` (7.0), `ivmodels`, `wildboottest`, `marginaleffects`, `polars` (2.0 or later, for marginaleffects), `doubleml` (0.11.0) and `econml`. `statsmodels` comes with statsforecast.

## LLM providers

The agent works with any model that pydantic-ai supports and that can call tools: OpenAI, Anthropic, Google (Gemini), Mistral, Groq, Ollama, AWS Bedrock and others. Pass the model as `"provider:model"`:

```python
from timecopilot import TimeCopilot

tc = TimeCopilot(llm="openai:gpt-4o-mini")       # needs OPENAI_API_KEY
tc = TimeCopilot(llm="google-gla:gemini-3.1-flash-lite")  # needs GOOGLE_API_KEY
```

Use the `google-gla:` prefix for a Google AI Studio key: without it, pydantic-ai may route the call to Vertex AI, which answers 403 with such a key. To pass the key explicitly:

```python
from google import genai
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

client = genai.Client(api_key="...", vertexai=False)
llm = GoogleModel("gemini-3.1-flash-lite", provider=GoogleProvider(client=client))
tc = TimeCopilot(llm=llm)
```

`TimeCopilot(llm=...)` builds the provider's client, which needs its key. `estimate` never calls the LLM: without a key, `TimeCopilot(llm="test")` (pydantic-ai's placeholder model) is enough for it.

## Google Colab

```python
!git clone https://github.com/laslo15829-cpu/timecopilot_for-Econometrics.git /content/tc
%cd /content/tc
!pip install -q -e .
```

Then restart the session (Runtime > Restart session) so that the new versions of the preinstalled packages are loaded. After a `git pull`, restart again: Python keeps the old modules in memory otherwise. In a notebook, `run_sync` needs a running event loop to be patched:

```python
import nest_asyncio

nest_asyncio.apply()
```

## Running the tests

```bash
pip install -e . pytest pytest-xdist pytest-asyncio pytest-mock pytest-rerunfailures
pytest -o addopts="" -n 4 -m "not docs and not live and not gift_eval and not distributed"
```

Tests marked `live` call a real LLM (they are skipped without its key); tests that download foundation models need network access to Hugging Face.
