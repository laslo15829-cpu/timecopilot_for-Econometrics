# Contributing

Your contributions are highly appreciated!

## Rules of this fork

Every contribution follows these rules:

- **Standard methods only.** Use only models and tests that are standard in academic or market econometrics, from maintained Python packages (statsmodels, arch, linearmodels, ivmodels, marginaleffects, DoubleML, EconML, ruptures…). Do not hand-write an estimator or a test that a package provides.
- **No R**, and no rpy2.
- **No hard-coded values or dates.** Name every constant and give its source (a textbook rule, a package default, a paper).
- **English only** in the package: code, messages, docstrings and tests.
- **The code writes the numbers.** Anything shown to the user (scores, tests, coefficients, report) is computed by the code; the LLM must not be the source of a number.
- **No leakage.** Specifications, transformations and diagnostics use only the data before each evaluation window.
- **Auto models keep a constant specification**: chosen once on the training history, then only the coefficients are re-estimated.
- **State the compute time** of a new feature or guide, and give a plot of each case in example scripts.
- Nothing is merged into `main` without the maintainer's explicit approval.

## Prerequisites

- Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
- Install [pre-commit](https://pre-commit.com/#install) (`uv tool install pre-commit`), then `pre-commit install --install-hooks`.
- For the agent tests and examples, a key for an LLM provider (for example `OPENAI_API_KEY` or `GOOGLE_API_KEY`). The tests that need one are marked `live` and skipped without it.

## Installation and Setup

```bash
git clone https://github.com/laslo15829-cpu/timecopilot_for-Econometrics.git
cd timecopilot_for-Econometrics
uv sync --frozen --all-extras --all-packages --group docs
```

Test under **Python 3.13**, the version of Google Colab:

```bash
UV_PROJECT_ENVIRONMENT=.venv313 uv sync --python 3.13 --frozen
```

## Running Tests

```bash
uv run pytest                      # default selection (see pyproject.toml)
uv run pytest -o addopts="" -n 4 tests/test_estimate.py   # one file, 4 workers
```

The default `addopts` exclude the markers `docs`, `live`, `gift_eval` and `distributed`. Tests that download foundation models need network access to Hugging Face.

For a change, run at least: `ruff check` and `ruff format --check`, the tests of the piece you changed, and the test file it touches most. When a shared list, prompt or output schema changes (`DEFAULT_MODELS`, `DEFAULT_VARIANCE_MODELS`, the agent's prompts, `ForecastAgentOutput`), also run `tests/test_mean_target_regression.py` (it freezes the tools and the output schema) and `tests/test_architecture.py` (it checks the layering of the agent, the evaluation layer and the models).

## Documentation Changes

The docs are built with [Zensical](https://zensical.org) (Python 3.11 or newer; the library itself supports 3.10, but the docs tooling is skipped there), which reads the site configuration and navigation from [`mkdocs.yml`](https://github.com/laslo15829-cpu/timecopilot_for-Econometrics/blob/main/mkdocs.yml). To preview them locally with live reload, run:

```bash
make serve-docs
```

To run the same strict build as CI (warnings such as broken links fail the build), run:

```bash
uv run --group docs zensical build
```

Zensical does not render Jupyter notebooks yet, so example pages under `docs/examples/` show up as `.ipynb` downloads in this preview. The deployed site converts them to pages at build time; to preview exactly what will be deployed (converted notebooks and the shared header), run `uv run tc-docs preview --local timecopilot=../timecopilot` from a checkout of [TimeCopilot/docs](https://github.com/TimeCopilot/docs).


### Documentation Notes

- The upstream deployment (preview-docs.timecopilot.dev and docs.timecopilot.dev, through the TimeCopilot/docs repository) publishes upstream TimeCopilot only; this fork's documentation is read on GitHub or built locally.
- Every guide states its compute time at the top, and every number quoted in the documentation comes from a run of the code (say which data and machine).

### File Naming Convention

All documentation files should use **kebab-case** (e.g., `model-hub.md`, `forecasting-parameters.md`). Kebab-case is widely used in static site generators and web contexts because it is URL-friendly, consistent, and avoids ambiguity with underscores or `camelCase`. Using a single convention improves readability and prevents broken links in deployment.

For further reference, see the [Google Developer Documentation Style Guide on file names](https://developers.google.com/style/filenames).

### Adding Models & Adapters

In order for new models and adapters to show up in TimeCopilot's documentation properly there are a couple steps to take:

- Add the model to the [Model hub](model-hub.md) table of its family, with its target and tags, and to its file in `docs/api/models` or the appropriate subdirectory. For adapters, it may also be good to create an example notebook in `docs/examples` and add it to the appropriate subsection under **Examples** in [mkdocs.yml](https://github.com/laslo15829-cpu/timecopilot_for-Econometrics/blob/main/mkdocs.yml) (e.g. Foundation Models → Family Guides, Integrations, Agent and LLMs).
    - when creating a new file in `docs/api/models` for this step, add that file in the API Reference section of [mkdocs.yml](https://github.com/laslo15829-cpu/timecopilot_for-Econometrics/blob/main/mkdocs.yml)
- A docstring should be present for the new model/adapter with an example in the `forecast()` method in a similar style to the [TimeCopilot agent query method](https://timecopilot.dev/api/agent/#timecopilot.agent.TimeCopilot.query). Note: when adding an adapter with its own dependencies you may need to add those dependencies as dev dependencies with `uv add new_dep --group dev`.

## Datasets

Prefer the datasets bundled with the packages (statsmodels `macrodata`, `grunfeld`, `nile`; arch `sp500`): they work offline and in tests. Upstream examples use datasets hosted at `https://timecopilot.s3.amazonaws.com/public/data/`.

## Forked Dependencies

TimeCopilot uses some forked Python packages, maintained under custom names on PyPI:


- **chronos-forecasting**
    - Forked from: [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)
    - TimeCopilot fork: [TimeCopilot/chronos-forecasting](https://github.com/TimeCopilot/chronos-forecasting/tree/feat/timecopilot-chronos-forecasting)
    - Published on PyPI as: [`timecopilot-chronos-forecasting`](https://pypi.org/project/timecopilot-chronos-forecasting/)


- **granite-tsfm**
    - Forked from: [ibm-granite/granite-tsfm](https://github.com/ibm-granite/granite-tsfm)
    - TimeCopilot fork: [TimeCopilot/granite-tsfm](https://github.com/TimeCopilot/granite-tsfm)
    - Published on PyPI as: [`timecopilot-granite-tsfm`](https://pypi.org/project/timecopilot-granite-tsfm/)

- **timesfm**
    - Forked from: [google-research/timesfm](https://github.com/google-research/timesfm)
    - TimeCopilot fork: [TimeCopilot/timesfm](https://github.com/TimeCopilot/timesfm)
    - Published on PyPI as: [`timecopilot-timesfm`](https://pypi.org/project/timecopilot-timesfm/)

- **tirex**
    - Forked from: [NX-AI/tirex](https://github.com/NX-AI/tirex)
    - TimeCopilot fork: [TimeCopilot/tirex](https://github.com/TimeCopilot/tirex)
    - Published on PyPI as: [`timecopilot-tirex`](https://pypi.org/project/timecopilot-tirex/)

- **toto**
    - Forked from: [DataDog/toto](https://github.com/DataDog/toto)
    - TimeCopilot fork: [TimeCopilot/toto](https://github.com/TimeCopilot/toto)
    - Published on PyPI as: [`timecopilot-toto`](https://pypi.org/project/timecopilot-toto/)

- **uni2ts**:
    - Forked from: [SalesforceAIResearch/uni2ts](https://github.com/SalesforceAIResearch/uni2ts)
    - TimeCopilot fork: [TimeCopilot/uni2ts](https://github.com/TimeCopilot/uni2ts)
    - Published on PyPI as: [`timecopilot-uni2ts`](https://pypi.org/project/timecopilot-uni2ts/)
