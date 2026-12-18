---
hide:
  - navigation
---

# TimeCopilot for Econometrics

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/laslo15829-cpu/timecopilot_for-Econometrics/blob/main/docs/examples/colab-quickstart.ipynb) Try it on Google Colab in one click (about 10 min, needs only the secret `GOOGLE_API_KEY`): [Google Colab](getting-started/colab.md).

A forecasting and estimation agent for economic and financial time series: one model zoo, two targets (the level of a series and the conditional variance of returns), and every number written by the code.

This is a fork of [TimeCopilot](https://github.com/TimeCopilot/timecopilot) (v0.0.43). It keeps the upstream agent, engine and foundation models, and adds an econometric layer built only on maintained Python packages (statsmodels, arch, linearmodels, ivmodels, marginaleffects, DoubleML, EconML, ruptures).

- **Forecast the level** (`target="mean"`): statistical, econometric (SARIMAX, ARDL, unobserved components), multivariate (VAR, VECM, dynamic factor), machine learning, neural and foundation models, compared by rolling cross-validation on MASE, with Diebold-Mariano tests and the Model Confidence Set. [Mean guide](guide/mean.md)
- **Forecast the variance** (`target="variance"`): the GARCH family, HAR, MIDAS, RiskMetrics, stochastic volatility and log(r²) models, compared on one-day-ahead QLIKE, with the 99% VaR and ES and their backtest. [Variance guide](guide/variance.md)
- **Estimate without forecasting** (`estimate`, no LLM): coefficients with standard errors and p-values, fit statistics, residual and input tests, an academic table. [Estimation guide](guide/estimation.md)
- **Causal and panel designs**: two-way fixed effects, instrumental variables, marginal effects, double machine learning with sensitivity analysis. [Causal guide](guide/causal.md)

## Where to start

1. [Introduction](getting-started/introduction.md): how the agent, the targets, the evaluation layer and the models fit together.
2. [Installation](getting-started/installation.md): install from GitHub, Google Colab, LLM providers.
3. [Quickstart](getting-started/quickstart.md): a mean forecast, a variance forecast, an estimation and follow-up questions.
4. [Model hub](model-hub.md): every model, its target, its tags and its package.

## Principles

- **Standard methods only.** Every model and test comes from a maintained package and is standard in academic or market econometrics. There is no R, and no hand-written estimator where a package exists.
- **The code writes the numbers.** Scores, tests, coefficients and the report are computed by the code; the LLM picks among the results and writes at most a short reason, and its sentences that quote unsupported numbers are removed.
- **No leakage.** Specifications, transformations and diagnostics are learned on the data before each evaluation window only.
- **One workflow.** The target is a parameter that selects components from one table (`TARGETS`); there is no parallel pipeline per target.
