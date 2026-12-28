# Mean target

`target="mean"` forecasts the level of a series. This page describes what the code does at each step of `analyze`.

!!! info "Compute time"
    Comparing the 19 models always compared on one monthly series of 144 points takes about 5 seconds on a 4-core CPU. Each optional model (machine learning, neural, foundation) adds from seconds to minutes; the LLM calls add their own latency.

## 1. Data

- `df` is sorted by `unique_id` and `ds`; repeated dates raise a warning.
- **Missing dates** inside a series are added with missing values (`complete_dates=True` for the mean), then the models that need regular dates run on them.
- **Missing values** of `y`: each model of one series is wrapped in [`Interpolated`][timecopilot.models.utils.preprocessing.Interpolated], which fills them by linear interpolation in time **inside each fit, from the data of that fit only**; after the last observed value it carries the last value forward. In a cross-validation, a value missing just before a cutoff is never interpolated with a value of the window it is judged on.
- Both appear in the report's **Preprocessing** section. See [Preprocessing](preprocessing.md).

## 2. Tests before modelling

On the history before the first cross-validation window (the evaluation windows are never seen):

- **ADF** (null: unit root) and **KPSS** (null: stationarity), per series;
- **Ljung-Box** (null: no autocorrelation) with 2m lags for a seasonal series of period m, else 10, at most n/5; on the differences of order `integration_order` when the ADF test does not reject a unit root (a trending series in levels always rejects);
- the tsfeatures chosen by the LLM (trend, seasonal strength, entropy, Hurst exponent, unit-root statistics…);
- with exogenous columns: **Granger** tests of each column against `y`, in the differenced form and by Toda-Yamamoto (valid whatever the orders of integration);
- with multivariate models: Granger tests of every ordered pair of series.

## 3. Comparison

**Rolling cross-validation.** 5 windows of `h` periods (fewer when the shortest series cannot hold them and keep two seasons, and at least `h` periods, for the first estimation). The first 4 windows compare the models; the last one scores the selected model after the choice.

**Which models.** Every usable model of the mean that is not `optional`, plus the SeasonalNaive baseline, plus the optional models (machine learning, neural, foundation) the LLM names: those the query asks for, else two or three that suit the series. The optional models run one after the other, each in its own process, within the time budget (7 minutes by default); those stopped by the budget, and those that fail on the data, are named in the report. Models that cannot run on the data are left out with a note: the estimators that do not forecast, the Box-Cox models on a series with zeros or negative values, MSTL on a series without season, the multivariate models without at least two series on the same dates.

**Fixed specification.** An Auto model (AutoARIMA, AutoETS, SARIMAX, ARDL, VAR…) chooses its specification once per series, on the history before the first window, and keeps it in every window: only its coefficients are re-estimated. The multivariate models choose theirs on the history of all the series side by side. The machine learning and neural models search their hyperparameters once, on the data before the first window, then are only trained again.

**Scores and tests**, all computed by the code:

- **MASE** of each model: absolute errors scaled by the in-sample MAE of the seasonal naive forecast on the history, averaged over series and windows;
- **Diebold-Mariano** tests (dieboldmariano package, Harvey correction) of the best model against the runner-up and against the baseline, on the scaled errors;
- the **Model Confidence Set** at 90% (Hansen, arch.bootstrap.MCS): the models that cannot be told apart from the best;
- the **forecast-error tests** of every model: mean error with its p-value (null: unbiased) and the **Mincer-Zarnowitz** joint test a=0, b=1 in y = a + b·forecast, with Newey-West standard errors over h−1 lags.

Example: the text the code writes for AirPassengers (144 monthly points, `h=12`):

```text
MASE over 4 rolling window(s) of 12 periods per series. The last window is kept to score the chosen model.
Diebold-Mariano AutoCES vs ThetaBoxCox: stat=-0.71, p-value=0.484
Diebold-Mariano AutoCES vs SeasonalNaive: stat=-1.91, p-value=0.063
Model Confidence Set at 90%: AutoARIMA, AutoCES, DynamicOptimizedTheta, AutoARIMABoxCox, AutoETSBoxCox, ThetaBoxCox, SARIMAX. ...
```

AutoCES had the lowest MASE (0.550), but the Model Confidence Set keeps 7 models, and the Diebold-Mariano test does not reject equal accuracy against the runner-up (p=0.484): the ranking among them is not significant. The report states this "winner's curse" explicitly.

**Selection.** The LLM selects a model; the code checks that it has the lowest MASE and sends the LLM back otherwise. `is_better_than_seasonal_naive` is computed by the code.

## 4. Forecast

The selected model is fitted on all the data and forecasts `h` periods with its intervals. For the econometric models the report's **Estimated model** section lists the specification, each coefficient with its standard error and p-value, and the residual tests. Exogenous columns get their future values from `X_df`, or are lagged by `h` (see [Exogenous regressors](exogenous.md)).

## 5. Anomalies

A value is an anomaly when it lies outside the model's **own out-of-sample** prediction interval: rolling windows of one season after the first two seasons of each series, each interval forecast without the values it judges. A model that cannot be estimated on two seasons (lags or state-space models on an annual series) starts after the comparison history instead. An optional model (machine learning, neural, foundation) is run over the history within what is left of the time budget; beyond it, anomalies are looked for in the comparison windows only, and the report says so.

## 6. Report

`result.report` (markdown): **Data** (tsfeatures and tests), **Preprocessing**, **Model comparison** (MASE of every model, tests), **Selected model** (its MASE against the baseline, its MASE on the last window, the winner's-curse note), **Estimated model**, **Forecast**, **Anomalies**. `result.plot()` draws the series, the forecast with its interval and the anomalies. See [Reports and LLM guards](reports.md).
