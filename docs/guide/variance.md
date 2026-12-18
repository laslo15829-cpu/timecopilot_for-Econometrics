# Variance target

`target="variance"` forecasts the conditional variance of returns, with the volatility (sigma), the 99% Value-at-Risk and Expected Shortfall, and backtests the VaR.

!!! info "Compute time"
    A full analysis of about 20 years of daily returns with the models always compared (arch, statsmodels and the statistical log(r²) models) took 8 to 12 minutes on Google Colab (1 CPU core), LLM included. Every model is re-estimated every day over 250 days, which is what costs. The optional models (machine learning, neural, foundation) add at most `time_budget` (7 minutes by default). `estimate` on the same returns takes under a second.

## 1. Data

- `y` must hold **returns** (in percent is best for the arch optimisers). A warning names the series that look like prices (all positive, first-order autocorrelation above 0.9); nothing is converted.
- Returns are **never filled**: no date is added, no value interpolated. The report's Preprocessing section says "None: the returns are used as given".
- Daily returns need `freq="B"`: trading calendars have holidays.

## 2. Periods

With `n` the length of the shortest series and `TEST_DAYS = 250`:

| Period | Length | Use |
|---|---|---|
| History | the rest | tests before modelling, choice of specification of the Auto models |
| Selection | up to 250 days | compare the models (QLIKE, Diebold-Mariano, MCS) |
| Backtest | the last 250 days | VaR backtest of the selected model, a score measured after the choice |

A series shorter than 550 days has no separate selection period: the comparison uses the backtest days too, and the texts say so. Below 300 days, the comparison falls back to cross-validation.

## 3. Tests before modelling

On the history only: **ARCH-LM** (null: no ARCH effect), **Ljung-Box** on the returns, **ADF**, **KPSS**, **Jarque-Bera** (null: normality), plus the tsfeatures chosen by the LLM.

## 4. Comparison

**One-day-ahead forecasts with daily re-estimation.** For each evaluation day, each model is re-estimated on the window of returns just before it (rolling window of fixed length), then forecasts one day ahead. An Auto model (AutoGARCH, AutoARIMAVol…) chooses its specification once and keeps it. The machine learning log(r²) models search their hyperparameters once and are re-estimated every 20 days.

**Which models.** Every variance model that is not `optional` (the arch and statsmodels models and the statistical log(r²) models), with the EWMA baseline, always run in full. Then the time budget starts: the optional models named by the LLM run, in a spawned process each, during the first half of `time_budget`; those stopped or not started are named as skipped.

**Scores and tests:**

- **QLIKE** = log σ² + r²/σ², averaged over the days (lower is better): with r² as a noisy proxy of the true variance, it ranks variance forecasts consistently (Patton, 2011), and it penalises under-prediction of the variance more than over-prediction;
- **Diebold-Mariano** tests of the best model against the runner-up and against EWMA, on the daily QLIKE losses;
- the **Model Confidence Set** (arch.bootstrap.MCS) on the daily losses;
- **calibration** of every model: the mean of r²/σ² (1 for a well-scaled forecast; Newey-West p-value) and Ljung-Box on r²/σ² (no volatility clustering left).

A model whose losses are not finite is named and left out of the MCS.

## 5. Forecast and risk

The selected model is fitted on all the returns and forecasts `h` days. `result.fcst_df` holds, per day, the variance (`{model}`), the mean forecast of the returns (`{model}-mean`), the volatility (`{model}-sigma`), and the 99% VaR and ES (`{model}-VaR-99`, `{model}-ES-99`, as positive losses):

- VaR and ES come from the model's estimated innovation law (normal, Student t, skewed t or GED, through arch's distributions): VaR = −(μ + σ·q₀.₀₁), ES = −(μ + σ·E[z | z < q₀.₀₁]), with μ the mean forecast of the model (zero unless it models the mean: ARGARCH, HARGARCH, GARCHInMean);
- the log(r²) models and StochVol estimate no law: their VaR uses the normal law.

`result.fits` holds each series' `VolatilityFit`: parameters with standard errors and p-values, law, persistence, and the parameters at a bound of their domain (`at_bound`). The report gives the persistence and the half-life of a shock, log(0.5)/log(persistence).

## 6. VaR backtest

Over the backtest days, the same one-day-ahead forecasts give each day's 99% VaR. The code counts the exceedances and runs:

- **Kupiec**'s test of unconditional coverage (vartests): is the exceedance rate 1%?
- **Christoffersen**'s test of independence: do exceedances cluster?

The backtest always checks the 99% VaR given in the forecast, whatever level the LLM passes to the tool.

## 7. Report

`result.report`: **Data and diagnostics**, **Preprocessing**, **Model comparison** (QLIKE of every model, tests), **Selected model** (with its QLIKE on the backtest days and whether they were used to choose), **Forecast and risk** (parameters, persistence, half-life, sigma, VaR, ES), **VaR backtest**, **Limits**. `result.plot()` draws the returns as grey bars, the ±2σ band of the forecast and the backtest VaR with its exceedances.

## Notes

- arch estimates poorly on returns of very small variance (about 1e-5): multiply returns by 100.
- A parameter at its bound (for example `alpha[1] = 0` in GJR-GARCH) has a non-standard distribution; its p-value is indicative.
- The label guard checks that the LLM does not call the variance a volatility or the reverse (see [Reports and LLM guards](reports.md)).
