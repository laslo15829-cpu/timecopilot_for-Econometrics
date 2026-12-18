# Parameters

This page lists every parameter of [`TimeCopilot`][timecopilot.agent.TimeCopilot], of its methods [`analyze`][timecopilot.agent.TimeCopilot.analyze] (and its alias `forecast`) and [`estimate`][timecopilot.agent.TimeCopilot.estimate], and how the agent fills the ones you leave out.

## The constructor

```python
from timecopilot import TimeCopilot

tc = TimeCopilot(
    llm="openai:gpt-4o-mini",  # any pydantic-ai model that can call tools
    forecasters=None,          # None: DEFAULT_MODELS + DEFAULT_VARIANCE_MODELS
    time_budget=None,          # None: the target's default
    retries=3,                 # passed to the pydantic-ai agents
)
```

| Parameter | Meaning |
|---|---|
| `llm` | the LLM, as `"provider:model"` or a pydantic-ai `Model` |
| `forecasters` | the model zoo. Each model goes to every target listed in its `supported_targets`; the baseline of a target (SeasonalNaive, EWMA) is added when missing. sktime forecasters are wrapped by `SKTimeAdapter` |
| `time_budget` | seconds allowed **on top of** the models that are always compared, which run in full: the optional models (machine learning, neural, foundation) and the VaR backtest stop in time, and the skipped models are named in the result. `None`: the target's default (7 minutes for the variance, no limit for the mean); `float("inf")`: no limit |
| other keyword arguments | passed to the pydantic-ai agents (for example `retries`) |

## `analyze` (and `forecast`)

```python
result = tc.analyze(
    df,                # DataFrame, or path/URL of a CSV or Parquet file
    h=None,            # horizon, in periods of freq
    freq=None,         # pandas frequency ("MS", "D", "B", "h", "QS"...)
    seasonality=None,  # length of the seasonal cycle, in periods
    query=None,        # question or instructions in natural language
    target=None,       # "mean" or "variance"
    X_df=None,         # future values of the exogenous columns
)
```

`forecast` takes the same arguments and calls `analyze`; it is kept for compatibility with upstream TimeCopilot.

### `freq`, `seasonality` and `h`

* **`freq`**: the pandas frequency of the dates (`"h"` hourly, `"D"` daily, `"B"` business days, `"W"` weekly, `"MS"` monthly start, `"QS"` quarterly start, `"YS"` yearly start…). See the [pandas offset aliases](https://pandas.pydata.org/docs/user_guide/timeseries.html#offset-aliases).
* **`seasonality`**: the length of the dominant cycle in periods of `freq` (12 for monthly data, 7 for daily data, 24 for hourly data…). See [`get_seasonality`][timecopilot.models.utils.forecaster.get_seasonality].
* **`h`**: how many periods to forecast.

The values are taken in this order:

1. **The query.** When `query` mentions a horizon, a frequency or a season length, a small LLM call extracts them (validated against the `DatasetParams` schema).
2. **The keyword arguments** fill what the query did not give.
3. **Inference from the data**: `freq` by [`maybe_infer_freq`][timecopilot.models.utils.forecaster.maybe_infer_freq], `seasonality` by `get_seasonality(freq)`, and `h = 2 * seasonality`.

!!! warning "Daily returns"
    Trading days have holidays, so pandas cannot infer their frequency: pass `freq="B"`.

When `freq`, `h` and `seasonality` are all given and there is no query, the parameters need no LLM call (the analysis itself still uses the agent).

### `target`

| Value | Forecasts | `y` holds |
|---|---|---|
| `"mean"` | the level of the series | levels |
| `"variance"` | the conditional variance, with sigma, the 99% VaR and ES | returns |

When `target` is `None`, the target is read from the query: first its words (volatility, variance, GARCH, value at risk, expected shortfall, VaR) by a fixed rule, then the LLM's reading of the query, else `"mean"`. When two readings disagree, the first one wins (the argument, then the words, then the LLM), a warning names the conflict, and the report starts with it. See [Targets](guide/targets.md).

### `query`

A question or instructions in natural language. It can set `freq`, `h` and `seasonality` (see above), name the target, ask for optional models, and its answer goes to `result.output.user_query_response`. Numbers in the answer must come from the tools: other numbers are sent back to the LLM, then removed.

### `X_df`

The values of the exogenous columns of `df` over the `h` forecast periods, when they are known in advance (calendar effects, planned prices, scenarios). One row per series and future date, with `unique_id`, `ds` and every exogenous column. Without `X_df`, each exogenous column is lagged by `h` periods, so that its forecast-period values are known. See [Exogenous regressors](guide/exogenous.md).

## `estimate`

```python
est = tc.estimate(
    df,             # as for analyze; extra columns are regressors, used as they are (not lagged)
    target=None,    # "mean" (default) or "variance"
    freq=None,      # inferred from the data if None
    h=None,         # horizon the Auto machine learning models tune on (default 1)
    models=None,    # aliases of the models to estimate (default: all the target's models)
    design=None,    # Design(...): roles of the columns for the causal estimators
)
```

An unknown alias in `models` raises `ValueError`. For the variance, only the models that are always compared are estimated by default (the optional ones give no standard errors). See [Estimation](guide/estimation.md) and [Causal and panel estimators](guide/causal.md).

## `query`

```python
answer = tc.query("Which model has the lowest MASE?")
print(answer.output)
```

Ask after `analyze`; `ValueError` otherwise. The last five exchanges are kept as context (`tc.clear_conversation_history()` clears them). `AsyncTimeCopilot` has the same methods as coroutines, plus `query_stream`.
