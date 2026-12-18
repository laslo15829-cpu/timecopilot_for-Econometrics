<p align="center">
  <img src="docs/assets/logos/timecopilot-econometrics-light.svg" alt="TimeCopilot for Econometrics" width="2000">
</p>

# TimeCopilot for Econometrics

*A forecasting and estimation agent for economic and financial time series: one model zoo, two targets (the level and the conditional variance), and every number written by the code.*

This repository is a fork of [TimeCopilot](https://github.com/TimeCopilot/timecopilot) (v0.0.43), the open-source agent that pairs large language models (LLMs) with forecasting models. The fork keeps the upstream engine, its foundation models and its API, and adds what an econometric or market analysis needs:

- **Two forecast targets** chosen at the entry point: `target="mean"` forecasts the level of a series; `target="variance"` forecasts the conditional variance of returns, with the volatility, the VaR and the ES.
- **An estimation task without LLM**, `TimeCopilot.estimate`, which returns coefficients with standard errors, p-values and intervals, fit statistics, residual tests and an academic table.
- **Econometric models** from maintained packages: SARIMAX, ARDL, unobserved components, VAR, VECM, VARMA and dynamic factor models (statsmodels); the GARCH family, HAR, MIDAS, RiskMetrics and in-mean models (arch); stochastic volatility (statsmodels).
- **Causal and panel estimators**: two-way fixed effects (linearmodels), instrumental variables with weak-instrument diagnostics (linearmodels, ivmodels), marginal effects (marginaleffects), double machine learning with sensitivity analysis (DoubleML, EconML).
- **Evaluation done by the code**: rolling cross-validation, MASE or QLIKE, Diebold-Mariano tests, the Model Confidence Set, forecast-error tests, VaR backtests (Kupiec, Christoffersen), unit-root, cointegration, break and Granger tests.
- **Guards against invented numbers**: the report is written from the tables, and a sentence of the LLM that quotes a number no tool returned, or that gives a number under the name of another quantity, is sent back for correction, then removed.

Everything comes from maintained Python packages: no R, no hand-written estimator where a package exists, no hard-coded value or date.

---

## Contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [What the agent does](#what-the-agent-does)
- [The estimation task](#the-estimation-task)
- [Model zoo](#model-zoo)
- [What you get back](#what-you-get-back)
- [Compute time](#compute-time)
- [Documentation](#documentation)
- [Credits and citation](#credits-and-citation)

---

## Installation

The fork is installed from GitHub (`pip install timecopilot` installs the upstream package, without the econometric layer):

```bash
pip install "git+https://github.com/laslo15829-cpu/timecopilot_for-Econometrics.git"
```

or, from a clone, in editable mode:

```bash
git clone https://github.com/laslo15829-cpu/timecopilot_for-Econometrics.git
cd timecopilot_for-Econometrics
pip install -e .
```

- Python 3.10 to 3.13. The package is tested under Python 3.13, the version of Google Colab.
- The double machine learning estimators (`DoubleMLPLR`, `LinearDMLCATE`) and the marginal effects of `OLSX` need Python 3.12 or later: DoubleML, EconML and marginaleffects are installed only there.
- The agent needs an LLM that supports tool calls. Any provider supported by [pydantic-ai](https://ai.pydantic.dev/models/overview/) works (OpenAI, Anthropic, Google Gemini, Mistral, Ollama, AWS Bedrock…). Set the provider's key as an environment variable, for example `OPENAI_API_KEY` or `GOOGLE_API_KEY`. `estimate` never calls the LLM, but `TimeCopilot(llm=...)` builds the provider's client, which needs its key: without one, pass `llm="test"` (pydantic-ai's placeholder model, never called by `estimate`).

On Google Colab, nothing is installed in a new session: run this cell first, before any other. It installs the fork, removes the preinstalled `torchvision` and `torchaudio` (they break once the fork installs its `torch`: `RuntimeError: operator torchvision::nms does not exist`), checks that `timecopilot` imports, then restarts the session by itself. Colab then shows "Your session crashed": this is expected. Run the next cells after the restart.

```python
import os
import subprocess
import sys

REPO = "https://github.com/laslo15829-cpu/timecopilot_for-Econometrics.git"
BRANCH = "main"  # or the branch of a pull request

if os.path.isdir("/content/tc/.git"):
    !git -C /content/tc fetch -q origin {BRANCH}
    !git -C /content/tc checkout -q {BRANCH}
    !git -C /content/tc pull -q --ff-only origin {BRANCH}
else:
    !git clone -q -b {BRANCH} {REPO} /content/tc
!pip install -q -e /content/tc nest-asyncio
!pip uninstall -y -q torchvision torchaudio

# Check the install in a fresh Python before restarting: on failure, the
# session is not restarted and the error is shown here.
check = subprocess.run(
    [sys.executable, "-c", "import timecopilot; print(timecopilot.__file__)"],
    capture_output=True,
    text=True,
)
if check.returncode != 0:
    raise RuntimeError("The install failed:\n" + check.stderr[-3000:])
print("installed:", check.stdout.strip())
os.kill(os.getpid(), 9)  # restarts the session: "session crashed" is expected
```

See [Installation](docs/getting-started/installation.md) for the check cell, the clean reinstall and Gemini on Colab.

---

## Quickstart

Install the fork first (see [Installation](#installation); on Google Colab, run the setup cell, then the examples in new cells after the restart). The examples use OpenAI and need `OPENAI_API_KEY`. To use Gemini instead, replace the `llm=` argument, as shown in [Installation](docs/getting-started/installation.md#llm-providers). On Colab, run `import nest_asyncio; nest_asyncio.apply()` once before the first call, and show each plot with `import matplotlib.pyplot as plt; plt.show()` if it does not appear.

### Forecast the level of a series (mean target)

```python
import pandas as pd
from timecopilot import TimeCopilot

# One row per series and date: unique_id, ds (dates), y (values).
# Any other column is an exogenous regressor.
df = pd.read_csv(
    "https://timecopilot.s3.amazonaws.com/public/data/air_passengers.csv",
    parse_dates=["ds"],
)

tc = TimeCopilot(llm="openai:gpt-4o-mini")
result = tc.analyze(df, freq="MS", h=12)

print(result.report)   # markdown report written from the numbers
print(result.fcst_df)  # forecast of the selected model, with its intervals
result.plot()          # the series, the forecast and the anomalies
```

### Forecast the variance of returns (variance target)

`y` must already hold returns, preferably in percent. The agent warns when a series looks like prices.

```python
import pandas as pd
from arch.data import sp500
from timecopilot import TimeCopilot

prices = sp500.load()["Adj Close"]
returns = 100 * prices.pct_change().dropna()
df = pd.DataFrame({"unique_id": "SP500", "ds": returns.index, "y": returns.values})

tc = TimeCopilot(llm="openai:gpt-4o-mini")
result = tc.analyze(df, target="variance", freq="B", h=5)

print(result.report)   # QLIKE comparison, sigma, 99% VaR and ES, VaR backtest
result.plot()          # the returns, the +/-2 sigma band and the backtest VaR
```

Pass `freq="B"` (business days) for daily returns: their calendar has holidays, so pandas cannot infer the frequency.

### Ask questions about the result

```python
answer = tc.query("Which models are in the Model Confidence Set?")
print(answer.output)
```

### Estimate without forecasting (no LLM)

```python
import pandas as pd
from statsmodels.datasets import macrodata
from timecopilot import TimeCopilot

data = macrodata.load_pandas().data
df = pd.DataFrame(
    {
        "unique_id": "US",
        "ds": pd.period_range("1959Q1", periods=len(data), freq="Q").to_timestamp(),
        "y": data["realcons"].diff(),  # change in real consumption
        "income": data["realdpi"].diff(),  # change in real disposable income
    }
).dropna()

# estimate never calls the LLM: "test" is pydantic-ai's placeholder model,
# which needs no API key (any LLM with its key set works as well)
tc = TimeCopilot(llm="test")
est = tc.estimate(df, models=["ARDL", "SARIMAX"])
print(est.text)  # each coefficient with its s.e., p-value and interval
print(est.academic_table())  # the models side by side, as in a paper
```

The academic table of this example, as printed (standard errors in parentheses, robust p-values in brackets, stars from the model-based p-values):

```text
                                                 ARDL                          SARIMAX
const                            3.586 (3.37) [0.340]
y.L1                         0.06704 (0.0707) [0.338]
y.L2                       0.1895*** (0.0658) [0.005]
y.L3                       0.2158*** (0.0652) [0.001]
income.L0                  0.2119*** (0.0381) [0.000]
income.L1                  0.1885*** (0.0398) [0.000]
long_run.income                      0.759*** (0.119)
income                                                      0.1201*** (0.0224) [0.042]
ar.L1                                                      -0.2381*** (0.0902) [0.051]
ma.L1                                                      -0.5428*** (0.0676) [0.000]
ma.S.L4                                                     -0.1637** (0.0725) [0.035]
sigma2                                                         776.8*** (63.3) [0.000]
Observations                                      199                              202
Mean of y                                       37.37                            37.37
S.d. of y                                       33.75                            33.75
Exogenous regressors                              Yes                              Yes
Standard errors       Model-based (likelihood or OLS)  Model-based (likelihood or OLS)
Log-likelihood                                 -926.5                           -954.4
AIC                                              1867                             1919
BIC                                              1890                             1935
HQIC                                             1876                             1926
ljungbox p                                      0.949                            0.871
arch_lm p                                       0.304                            0.040
jarque_bera p                                   0.009                            0.007
breusch_pagan p                                 0.000                            0.025
cusum p                                         0.653
```

### Command line

```bash
# one-shot analysis
timecopilot forecast https://otexts.com/fpppy/data/AirPassengers.csv --llm openai:gpt-4o-mini
timecopilot forecast returns.csv --target variance --freq B --horizon 5 --llm openai:gpt-4o-mini

# interactive chat
timecopilot --llm openai:gpt-4o-mini
```

---

## What the agent does

`TimeCopilot.analyze(df, target=...)` runs one workflow for both targets. The target only chooses the components (metric, baseline, comparison, forecast, anomalies, report), read from one table, `TARGETS` in `timecopilot/evaluation/targets.py`:

| Step | Mean target | Variance target |
|---|---|---|
| Input | levels; missing dates and values are filled for the models, and the report says so | returns, used as given (never filled) |
| Tests before modelling (on the history only) | ADF, KPSS, Ljung-Box; tsfeatures | ARCH-LM, Ljung-Box, ADF, KPSS, Jarque-Bera; tsfeatures |
| Comparison | rolling cross-validation over 5 windows of `h` periods (4 to compare, the last to score the choice); MASE | one-day-ahead forecasts, re-estimated every day, over 250 days; QLIKE |
| Baseline, always compared | SeasonalNaive | EWMA |
| Comparison tests | Diebold-Mariano, Model Confidence Set at 90%, bias and Mincer-Zarnowitz tests of the errors | Diebold-Mariano, Model Confidence Set, calibration of r²/variance |
| Score measured after the choice | last cross-validation window | VaR backtest over the last 250 days (series of 550 days or more) |
| Forecast | point forecast and intervals | variance, sigma, 99% VaR and ES |
| Anomalies | values outside the model's own out-of-sample interval | 99% VaR exceedances, Kupiec and Christoffersen tests |

Every model that is not tagged `optional` (statistical and econometric models; the arch and statsmodels variance models) is always compared, whatever the LLM asks. The LLM may add optional models (machine learning, neural, foundation) within a time budget. The selected model must be the one with the lowest score: the code checks the LLM's choice and sends it back otherwise.

See [How it works](docs/getting-started/introduction.md), and the [mean](docs/guide/mean.md) and [variance](docs/guide/variance.md) guides.

---

## The estimation task

`TimeCopilot.estimate(df, target=..., models=..., design=...)` estimates each model on all the data and forecasts nothing. No LLM is called.

- **Coefficients** with standard errors, p-values and 95% intervals; robust p-values (QMLE sandwich or Newey-West); long-run multipliers of the ARDL model.
- **Fit statistics**: observations, log-likelihood, AIC, BIC, HQIC; R² within, between and overall for panels.
- **Residual tests**: Ljung-Box, McLeod-Li, ARCH-LM, Jarque-Bera, Durbin-Watson, Breusch-Pagan, White, CUSUM.
- **Input tests**: unit roots (ADF, Phillips-Perron, DF-GLS, Zivot-Andrews, KPSS), Bai-Perron breaks, variance inflation factors, Johansen cointegration rank.
- **Causal designs** through `Design(treatment=..., instruments=..., cluster=..., interactions=..., moderators=...)`.
- **Outputs**: `est.table` (one row per model, series and term), `est.text`, `est.notes`, `est.academic_table()`, `est.plot()`, `est.plot_residuals(model)`.

See the [estimation guide](docs/guide/estimation.md) and the [causal and panel guide](docs/guide/causal.md).

---

## Model zoo

One zoo serves both targets: each model declares the targets it supports in its `supported_targets` tag.

| Family | Models | Target | Use by default |
|---|---|---|---|
| Statistical (statsforecast) | ADIDA, AutoARIMA, AutoCES, AutoETS, CrostonClassic, DynamicOptimizedTheta, HistoricAverage, IMAPA, SeasonalNaive, Theta, ZeroModel | mean | always compared |
| Prophet | Prophet | mean | always compared |
| Preprocessing learned in each fit | MSTL (STL seasonal adjustment), BoxCox(AutoARIMA), BoxCox(AutoETS), BoxCox(Theta) | mean | always compared (positive or seasonal series) |
| Econometric, one series (statsmodels) | SARIMAX, ARDL, UnobservedComponentsX | mean | always compared |
| Multivariate (statsmodels) | VAR, VECM, DynamicFactor; VARMA on request | mean | always compared with two series or more on the same dates |
| Panel and causal estimators | PanelFE, IV2SLS, OLSX, DoubleMLPLR, LinearDMLCATE | mean | `estimate` only |
| Machine learning, neural, foundation | AutoLGBM, AutoNHITS, Chronos, TimesFM, Moirai, TiRex, Toto… | mean | optional (added by the LLM) |
| GARCH family (arch) | GARCH, GJRGARCH, TARCH, EGARCH, APARCH, FIGARCH, HARCH, AutoGARCH | variance | always compared |
| Mean and variance jointly (arch) | ARGARCH, HARGARCH, GARCHInMean | variance | always compared |
| Other variance models | MIDASHyperbolic, RiskMetrics2006, EWMA, ConstantVariance (arch); StochVol (statsmodels) | variance | always compared |
| log(r²) envelope, statistical | AutoARIMAVol, AutoETSVol, AutoCESVol, ThetaVol, DynamicOptimizedThetaVol | variance | always compared |
| log(r²) envelope, other | 8 machine learning, 5 neural and up to 16 foundation models (ChronosVol, TimesFMVol…) | variance | optional |

See the [model hub](docs/model-hub.md) for every model, its tags and its package.

---

## What you get back

`analyze` returns a pydantic-ai result with:

| Attribute | Content |
|---|---|
| `result.output` | `ForecastAgentOutput`: the selected model, the analysis fields (rewritten by the code from the numbers) and the answer to the query |
| `result.report` | markdown report. Mean: Data, Preprocessing, Model comparison, Selected model, Estimated model, Forecast, Anomalies. Variance: Data and diagnostics, Preprocessing, Model comparison, Selected model, Forecast and risk, VaR backtest, Limits |
| `result.plot()` | matplotlib figure of the selected model |
| `result.fcst_df` | forecast of the selected model (variance: also the `-mean`, `-sigma`, `-VaR-99` and `-ES-99` columns) |
| `result.eval_df` | score of every compared model (MASE or QLIKE) |
| `result.cv_df` | out-of-sample forecasts used to compare the models |
| `result.anomalies_df` | anomalies (mean) or VaR backtest (variance) |
| `result.features_df` | tsfeatures of each series |
| `result.fits` | fitted variance models (parameters, law, persistence) |
| `result.compare_note`, `result.forecast_note`, `result.preprocessing_note` | the texts of the tests, of the estimated model and of the preprocessing |

See [reports and LLM guards](docs/guide/reports.md).

---

## Compute time

Measured on a CPU without GPU, on the bundled datasets of statsmodels and arch:

| Task | Data | Time |
|---|---|---|
| `estimate`, ARDL and SARIMAX | 202 quarterly points | about 2 s |
| `estimate`, GARCH, GJRGARCH and EGARCH | 5,030 daily returns | under 1 s |
| `estimate`, PanelFE and OLSX | 11 firms over 20 years | about 5 s |
| Mean comparison of the 19 models always compared on one series | 144 monthly points | about 5 s |
| Full variance analysis with Gemini, models always compared | about 20 years of daily returns, Google Colab (1 CPU core) | 8 to 12 min |

The LLM calls add their own latency. The optional models run within `time_budget` (7 minutes by default for the variance; no limit for the mean). See [compute time](docs/guide/compute-time.md).

---

## Documentation

The documentation sources are in [`docs/`](docs/):

- Getting started: [introduction](docs/getting-started/introduction.md), [installation](docs/getting-started/installation.md), [quickstart](docs/getting-started/quickstart.md), [forecasting parameters](docs/forecasting-parameters.md), [model hub](docs/model-hub.md).
- Guides: [targets](docs/guide/targets.md), [mean](docs/guide/mean.md), [variance](docs/guide/variance.md), [exogenous regressors](docs/guide/exogenous.md), [multivariate models](docs/guide/multivariate.md), [estimation](docs/guide/estimation.md), [causal and panel](docs/guide/causal.md), [preprocessing](docs/guide/preprocessing.md), [reports and LLM guards](docs/guide/reports.md), [compute time](docs/guide/compute-time.md), [architecture](docs/guide/architecture.md).
- [Changes in this fork](docs/changelogs/fork.md), [roadmap](docs/community/roadmap.md), [contributing](docs/contributing.md).

To build the site locally: `uv sync --group docs`, then `uv run zensical serve`.

---

## Credits and citation

The agent, the forecasting engine (`foundationforecast`), the foundation models and the GIFT-Eval integration come from TimeCopilot, by Azul Garza and Renée Rosillo. Please cite their paper:

```
@misc{garza2025timecopilot,
      title={TimeCopilot},
      author={Azul Garza and Renée Rosillo},
      year={2025},
      eprint={2509.00616},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2509.00616},
}
```

The econometric layer relies on [statsmodels](https://www.statsmodels.org), [arch](https://arch.readthedocs.io), [linearmodels](https://bashtage.github.io/linearmodels/), [ivmodels](https://github.com/mlondschien/ivmodels), [marginaleffects](https://marginaleffects.com), [DoubleML](https://docs.doubleml.org), [EconML](https://econml.azurewebsites.net), [ruptures](https://centre-borelli.github.io/ruptures-docs/), [wildboottest](https://github.com/py-econometrics/wildboottest), [dieboldmariano](https://pypi.org/project/dieboldmariano/) and [vartests](https://pypi.org/project/vartests/). License: MIT, as upstream.
