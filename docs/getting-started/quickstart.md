# Quickstart

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/laslo15829-cpu/timecopilot_for-Econometrics/blob/main/docs/examples/colab-quickstart.ipynb) All of this on Google Colab in one click: see [Google Colab](colab.md).

!!! info "Compute time"
    Each example below runs in seconds to a few minutes on a 4-core CPU, plus the latency of the LLM calls. The variance analysis is the longest: 8 to 12 minutes on Google Colab for about 20 years of daily returns. See [Compute time](../guide/compute-time.md).

!!! warning "Before the examples"
    Install the fork first (see [Installation](installation.md)). On Google Colab, a new session has nothing installed: open the [Colab quickstart notebook](colab.md), or run its install cell, then the examples in new cells after the restart. The examples use OpenAI and need `OPENAI_API_KEY`; for Gemini, replace the `llm=` argument as shown in [LLM providers](installation.md#llm-providers). On Colab, run `import nest_asyncio; nest_asyncio.apply()` once before the first call.

## The input data

Every call takes a pandas `DataFrame` (or the path or URL of a CSV or Parquet file) in long format:

| Column | Content |
|---|---|
| `unique_id` | name of the series (one value for one series) |
| `ds` | date |
| `y` | value: a level for the mean target, a return for the variance target |
| any other column | an exogenous regressor (see [Exogenous regressors](../guide/exogenous.md)) |

## 1. Forecast the level of a series

```python
import pandas as pd
from timecopilot import TimeCopilot

df = pd.read_csv(
    "https://timecopilot.s3.amazonaws.com/public/data/air_passengers.csv",
    parse_dates=["ds"],
)
tc = TimeCopilot(llm="openai:gpt-4o-mini")
result = tc.analyze(df, freq="MS", h=12)

print(result.output.selected_model)  # the model with the lowest MASE
print(result.eval_df)                # MASE of every compared model
print(result.fcst_df)                # its forecast, with intervals
print(result.report)                 # the markdown report
result.plot()                        # series, forecast and anomalies
```

What happens (see [Mean target](../guide/mean.md)):

- The 19 models that are always compared on one series (statistical, Prophet, MSTL, the Box-Cox variants, SARIMAX, ARDL and the unobserved components model) and the SeasonalNaive baseline are evaluated by rolling cross-validation; the LLM may add optional models (machine learning, neural, foundation).
- The code computes the MASE, the Diebold-Mariano tests, the Model Confidence Set and the bias and Mincer-Zarnowitz tests of the forecast errors, and checks that the LLM selects the lowest MASE.
- `result.report` lists the data tests, the preprocessing, the comparison, the estimated model (coefficients, standard errors, residual tests), the forecast and the anomalies.

## 2. Forecast the variance of returns

```python
import pandas as pd
from arch.data import sp500
from timecopilot import TimeCopilot

prices = sp500.load()["Adj Close"]
returns = 100 * prices.pct_change().dropna()
df = pd.DataFrame({"unique_id": "SP500", "ds": returns.index, "y": returns.values})

tc = TimeCopilot(llm="openai:gpt-4o-mini")
result = tc.analyze(df, target="variance", freq="B", h=5)

print(result.eval_df)   # QLIKE of every compared model
print(result.fcst_df)   # variance, sigma, VaR-99 and ES-99 of the selected model
print(result.report)
result.plot()           # returns, +/-2 sigma band, backtest VaR and its exceedances
```

- `y` must hold returns (in percent is best for the arch optimisers). A warning names any series that looks like prices.
- Use `freq="B"` for daily returns: trading days have holidays, so pandas cannot infer the frequency.
- The target can also come from the query: `tc.analyze(df, freq="B", query="forecast the volatility")` selects the variance.

See [Variance target](../guide/variance.md).

## 3. Ask follow-up questions

```python
answer = tc.query("Is the selected model better than the baseline, and by how much?")
print(answer.output)
```

The question agent sees the tables of the last analysis. Its sentences that quote a number found in no table are removed, and the answer ends with a note saying how many were removed. If the question asks for another horizon or frequency, the agent can run the analysis again first, with the same target and exogenous values.

## 4. Estimate without forecasting

`estimate` calls no LLM. It estimates each model on all the data and returns the econometric reading.

```python
import pandas as pd
from arch.data import sp500
from timecopilot import TimeCopilot

prices = sp500.load()["Adj Close"]
returns = 100 * prices.pct_change().dropna()
df = pd.DataFrame({"unique_id": "SP500", "ds": returns.index, "y": returns.values})

tc = TimeCopilot(llm="test")  # placeholder model: estimate never calls the LLM
est = tc.estimate(df, target="variance", freq="B", models=["GARCH", "GJRGARCH", "EGARCH"])
print(est.academic_table())
```

Output (5,030 daily returns from 1999 to 2018; under one second):

```text
                                                GARCH                         GJRGARCH                           EGARCH
omega                           0.008546*** (0.00277)             0.01482*** (0.00298)             0.004756** (0.00202)
alpha[1]                          0.09496*** (0.0115)                      0 (0.00903)               0.1352*** (0.0141)
beta[1]                            0.9037*** (0.0113)               0.8968*** (0.0131)              0.9786*** (0.00339)
nu                                   6.864*** (0.697)                  8.068*** (0.95)                 7.767*** (0.862)
gamma[1]                                                            0.1948*** (0.0231)              -0.1593*** (0.0135)
Mean of y                                     0.02143                          0.02143                          0.02143
S.d. of y                                       1.203                            1.203                            1.203
Exogenous regressors                               No                               No                               No
Standard errors       Model-based (likelihood or OLS)  Model-based (likelihood or OLS)  Model-based (likelihood or OLS)
ljungbox p                                      0.009                            0.027                            0.010
arch_lm p                                       0.209                            0.192                            0.173
jarque_bera p                                   0.000                            0.000                            0.000
```

Reading it: the Student-t degrees of freedom (`nu`) are around 7, so the returns have fat tails; in the GJR model `alpha[1]` sits at its lower bound 0 and the asymmetry `gamma[1]` carries the whole reaction to negative returns; no ARCH effect is left in the standardized residuals (ARCH-LM p above 0.17).

See [Estimation](../guide/estimation.md) for the mean target, the residual and input tests, and the plots, and [Causal and panel estimators](../guide/causal.md) for `Design`.

## 5. Command line

```bash
timecopilot forecast https://otexts.com/fpppy/data/AirPassengers.csv --llm openai:gpt-4o-mini
timecopilot forecast returns.csv --target variance --freq B --horizon 5
timecopilot forecast data.csv --query "How many passengers in total over the next 12 months?"
timecopilot --llm openai:gpt-4o-mini   # interactive chat
```

Options of `timecopilot forecast`: `--llm/-l`, `--freq/-f`, `--horizon/-h`, `--seasonality/-s`, `--query/-q`, `--target/-t`, `--retries/-r`.
