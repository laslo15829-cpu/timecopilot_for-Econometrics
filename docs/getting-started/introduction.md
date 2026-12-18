# Introduction

TimeCopilot for Econometrics is an agent that forecasts and explains economic and financial time series. A large language model (LLM) drives the workflow through tools; the code computes every score, test and coefficient, and writes the report.

It answers three kinds of questions:

| Question | Call | LLM |
|---|---|---|
| What will the level of this series be? | `analyze(df, target="mean")` | yes |
| What will the volatility, VaR and ES of these returns be? | `analyze(df, target="variance")` | yes |
| What are the coefficients, and do the residuals pass the tests? | `estimate(df, target=..., design=...)` | no |
| A follow-up question on the last analysis | `query("...")` | yes |

## Architecture

The package has three layers. Each one knows only the layer below it.

```text
 TimeCopilot (timecopilot/agent.py)
   orchestration only: parses the input, gives the LLM its tools, checks its answer,
   rewrites the text fields from the numbers, attaches report and plot
        |
        |  get_target(target) -> TargetSpec
        v
 Evaluation layer (timecopilot/evaluation/)
   targets.py    TARGETS = {"mean": TargetSpec, "variance": TargetSpec}
   mean.py       MASE cross-validation, error tests, anomalies, report, plot
   variance.py   QLIKE one-day-ahead forecasts, VaR/ES, VaR backtest, report, plot
   measures.py   losses and tests, with no knowledge of the agent nor of the models
   estimation.py the estimate task: table, text, academic table, plots
        |
        |  Forecaster contract: forecast, cross_validation, estimate, residuals,
        |  fixed_specification, fits_ (variance), class tags
        v
 Model zoo (timecopilot/models/)
   stats.py        statsforecast models, MSTL, arch and statsmodels variance models
   econometrics.py SARIMAX, ARDL, UnobservedComponentsX, VAR, VECM, VARMA, DynamicFactor
   panel.py        PanelFE, IV2SLS, OLSX, DoubleMLPLR, LinearDMLCATE
   ml.py, neural.py, prophet.py, foundation/, ensembles/
   utils/forecaster.py    Forecaster, VolatilityForecaster, LogVarianceForecaster
   utils/preprocessing.py BoxCox, Interpolated, fill_missing
   utils/design.py        Design (roles of the columns for causal estimators)
```

- **The agent** never tests the target name. It reads what changes between targets from `TARGETS[target]`: the metric, the baseline, the comparison, the forecast, the anomaly detection, the factual texts, the report, the plot, the time budget, the estimation and the preprocessing.
- **The evaluation layer** takes a dataset and models, and returns tables and factual text. It knows nothing of the agent or the LLM, like the GIFT-Eval integration of upstream TimeCopilot.
- **The models** declare what they can do with class tags (`supported_targets`, `exogenous`, `multivariate`, `optional`, `forecasts`, `needs_design`…). The evaluation reads the tags; it never lists model names.

See [Architecture](../guide/architecture.md) for the full contract and how to add a model or a target.

## One analysis, step by step

When you call `tc.analyze(df, h=12, freq="MS")`:

1. **Input.** `df` is validated and sorted by series and date. The target comes from `target=`, else from the words of the query (volatility, variance, GARCH, VaR, expected shortfall), else from the LLM's reading of the query, else `"mean"`; a warning names any disagreement. For the mean, missing dates are added and missing values are filled for the models (never for returns). Exogenous columns are split from `y` (see [Exogenous regressors](../guide/exogenous.md)).
2. **Features and diagnostics** (`tsfeatures_tool`). The LLM picks tsfeatures; the code adds the target's tests (ADF, KPSS, Ljung-Box for the mean; ARCH-LM, Ljung-Box, ADF, KPSS, Jarque-Bera for the variance), computed on the history before the evaluation windows only.
3. **Comparison** (`cross_validation_tool`). Every model of the target that is not `optional` is compared, plus the baseline, plus the optional models the LLM names. The code computes the scores (MASE or QLIKE), the Diebold-Mariano tests, the Model Confidence Set and the forecast-error tests.
4. **Forecast** (`forecast_tool`). The selected model is fitted on all the data. Its estimated coefficients, with standard errors, p-values and residual tests, go into the report.
5. **Anomalies** (`detect_anomalies_tool`). Mean: values outside the model's own out-of-sample interval. Variance: the 99% VaR backtest.
6. **Checks of the answer.** The selected model must have the lowest score; `is_better_than_seasonal_naive` is computed by the code; numbers that no tool returned and numbers given under the wrong quantity are sent back to the LLM, then removed.
7. **Result.** The text fields are rewritten from the tables, and `result.report` and `result.plot()` are attached.

## What changed from upstream TimeCopilot

Upstream TimeCopilot forecasts the level of a series with foundation, statistical, machine learning and neural models, chosen by the LLM on MASE. This fork keeps all of it and adds the variance target, the econometric and causal models, the estimation task, the statistical tests, the preprocessing learned in each fit, and the guards on the LLM's numbers. See [Changes in this fork](../changelogs/fork.md).
