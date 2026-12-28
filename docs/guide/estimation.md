# Estimation

`TimeCopilot.estimate` gives the econometric reading of a target: each model estimated on **all** the data, with no forecast evaluation and **no LLM call**. Every number comes from the models' packages.

!!! info "Compute time"
    About 2 seconds for ARDL and SARIMAX on 200 quarterly points; under a second for three GARCH models on 5,000 daily returns; about 5 seconds for PanelFE and OLSX on 11 firms over 20 years (4-core CPU). The double machine learning estimators fit random forests with 5-fold cross-fitting and take longer.

```python
import pandas as pd
from statsmodels.datasets import macrodata
from timecopilot import TimeCopilot

data = macrodata.load_pandas().data
df = pd.DataFrame(
    {
        "unique_id": "US",
        "ds": pd.period_range("1959Q1", periods=len(data), freq="Q").to_timestamp(),
        "y": data["realcons"].diff(),
        "income": data["realdpi"].diff(),
    }
).dropna()

tc = TimeCopilot(llm="test")  # placeholder model: estimate never calls the LLM
est = tc.estimate(df, models=["ARDL", "SARIMAX", "AutoETS"])
```

## Arguments

| Argument | Meaning |
|---|---|
| `df` | the data; extra columns are regressors, used as they are (contemporaneous, not lagged) by the models tagged `exogenous` |
| `target` | `"mean"` (default) or `"variance"` (then `y` holds returns; regressors are left out, with a note) |
| `freq` | inferred from the data if `None` (pass `"B"` for daily returns) |
| `h` | horizon the Auto machine learning models tune themselves on (default 1); nothing is forecast |
| `models` | aliases of the models to estimate; default: the models of the target that are always compared (name the machine learning ones to get their importances) |
| `design` | [`Design`][timecopilot.models.utils.design.Design], the roles of the columns for the causal estimators (see [Causal and panel estimators](causal.md)) |

## What `estimate` returns

An [`EstimationResult`][timecopilot.evaluation.estimation.EstimationResult]:

| Attribute | Content |
|---|---|
| `est.table` | one row per model, series and term: `model`, `unique_id`, `term`, `estimate`, `std_error`, `pvalue`, `kind` |
| `est.text` | the table in words |
| `est.notes` | the models left out and why, the input tests, the assumptions of the causal estimators |
| `est.academic_table(models=None)` | the models side by side, as in a paper |
| `est.plot(models=None)` | one panel per model (at most 6): coefficients with 95% intervals, or permutation importances |
| `est.plot_residuals(model, unique_id=None)` | residuals over time, their autocorrelation function and their normal QQ plot, one row per equation |
| `est.residuals` | the residuals of each (model, series) |

The `kind` column of the table:

| kind | Rows |
|---|---|
| `coefficient` | estimated parameters, with standard error and p-value |
| `statistic` | fit statistics: `nobs`, `llf`, `aic`, `bic`, `hqic`, R² (within, between, overall for panels), number of units and clusters… |
| `diagnostic` | tests: residual tests (statistic in `estimate`, p-value in `pvalue`), robust p-values (`"{term}: robust"`), Driscoll-Kraay and wild bootstrap p-values, IV diagnostics |
| `marginal`, `cate` | marginal effects (OLSX) and conditional average treatment effects (LinearDMLCATE) |
| `importance` | permutation importances of the machine learning models |

A model is named in the notes, and left out, when it gives no inference (`None`: foundation models, set or forecast-only models such as AutoETS), when it does not apply (for example a multivariate model on one series), or when it fails.

## The text

For the example above (real output, abridged):

```text
ARDL on US:
  const = 3.586 (s.e. 3.37, p=0.289, 95% interval [-3.022, 10.19]; not significant at 0.05)
  y.L1 = 0.06704 (s.e. 0.0707, p=0.344, 95% interval [-0.07153, 0.2056]; not significant at 0.05)
  y.L2 = 0.1895 (s.e. 0.0658, p=0.004, 95% interval [0.06051, 0.3185]; significant at 0.05)
  y.L3 = 0.2158 (s.e. 0.0652, p=0.001, 95% interval [0.08799, 0.3437]; significant at 0.05)
  income.L0 = 0.2119 (s.e. 0.0381, p=0.000, 95% interval [0.1373, 0.2866]; significant at 0.05)
  income.L1 = 0.1885 (s.e. 0.0398, p=0.000, 95% interval [0.1105, 0.2666]; significant at 0.05)
  long_run.income = 0.759 (s.e. 0.119, p=0.000, 95% interval [0.5258, 0.9922]; significant at 0.05)
  tests: ... ljungbox p=0.949 (no autocorrelation not rejected); ljungbox_squared p=0.299 (no autocorrelation
  of the squares not rejected); arch_lm p=0.304 (no ARCH effect not rejected); jarque_bera p=0.009 (normality
  rejected); durbin_watson=1.9; breusch_pagan p=0.000 (homoskedasticity rejected); white p=0.000
  (homoskedasticity rejected); cusum p=0.653 (stable coefficients not rejected)
  nobs=199, llf=-926.5, aic=1867, bic=1890, hqic=1876, ljungbox_pvalue=0.9021
```

and the notes:

```text
No inference: AutoETS (no standard errors: pretrained, set or forecast-only models).
Unit-root tests (null: unit root; KPSS: stationarity; Zivot-Andrews allows one break):
US: ADF p=0.001, PhillipsPerron p=0.000, DFGLS p=0.000, ZivotAndrews p=0.036, KPSS p=0.010
US: breaks in the coefficients of y on the constant and the regressors (Bai-Perron, BIC): 1982-10-01
```

Reading it: a 1-unit rise in income growth raises consumption growth by 0.21 in the same quarter and by 0.76 in the long run; the residuals are not autocorrelated but are heteroskedastic (Breusch-Pagan, White), so the robust p-values (shown in brackets in the academic table) are the ones to read; Bai-Perron finds a break in 1982Q4.

## Inference by model family

| Family | Coefficients | Robust p-values | Notes |
|---|---|---|---|
| SARIMAX, UnobservedComponentsX, VARMA, DynamicFactor | maximum likelihood (statsmodels) | QMLE sandwich (`cov_params_robust`) | residuals exclude the diffuse start of the state-space model (`loglikelihood_burn`) |
| ARDL | OLS | Newey-West, lags floor(4·(n/100)^(2/9)) | long-run multipliers with delta-method standard errors (`UECM.from_ardl`), skipped when a regressor has order 0 |
| VAR, VECM | OLS / reduced rank (statsmodels) | | coefficients named `"equation: parameter"`; Johansen rank in the notes |
| GARCH family, StochVol | maximum likelihood (arch, statsmodels) | | persistence; parameters at a bound flagged |
| PanelFE, IV2SLS, OLSX, DML | see [Causal and panel estimators](causal.md) | clustered | |
| Machine learning | permutation importance (scikit-learn): the drop of R² when a feature is shuffled | | no coefficients; explains the model, not a test |
| Foundation models, AutoETS, set models (EWMA, RiskMetrics2006) | none | | named in the notes |

## Residual tests

For each fit (and each equation of a multivariate fit), from statsmodels and scipy:

| Test | Null hypothesis |
|---|---|
| `ljungbox` | no autocorrelation (10 lags, at most n/5; the degrees of freedom are not reduced by the number of estimated parameters) |
| `ljungbox_squared` (McLeod-Li) | no autocorrelation of the squares |
| `arch_lm` (Engle) | no ARCH effect |
| `jarque_bera` | normality |
| `durbin_watson` | statistic only, no p-value; not for standardized residuals; not valid with a lagged dependent variable (ARDL, VAR), shown anyway |
| `breusch_pagan`, `white` | homoskedasticity (regression models) |
| `cusum` | stable coefficients (Ploberger-Krämer CUSUM of the OLS residuals; least-squares models only) |

The variance models are tested on their standardized residuals. Panel residuals have no time order: only Jarque-Bera, Breusch-Pagan and White are run.

## Input tests

In the notes, per series of the mean target:

- **unit roots** (arch.unitroot, lags by AIC): ADF, Phillips-Perron, DF-GLS, Zivot-Andrews (one break allowed) and KPSS (null: stationarity); a test the series is too short for is skipped;
- **structural breaks** in the coefficients of y on the constant and the regressors: Bai-Perron's global minimum of the sum of squared residuals by dynamic programming (ruptures `Dynp`, linear cost), number of breaks by BIC up to 5, at least 15% of the sample between breaks; the dates are given. Bai and Perron's sup-F tests have no maintained Python implementation;
- **variance inflation factors** of the regressors (above 10: the coefficient is imprecise);
- for series side by side on the same dates, **Johansen**'s cointegration rank (trace and maximum eigenvalue at 5%).

## The academic table

`est.academic_table()` puts each model and series in a column: each coefficient with its significance stars (*** 1%, ** 5%, * 10%) over its standard error in parentheses, the robust p-value in brackets when the model has one; then the footer: observations, mean and standard deviation of y, exogenous regressors (Yes/No), type of standard errors, fit statistics (log-likelihood, AIC, BIC, HQIC, R²) and the p-values of the main residual tests (Ljung-Box, ARCH-LM, Jarque-Bera, Breusch-Pagan, CUSUM). Every cell is read from the table or the data. AIC and BIC are comparable only between models fitted on the same observations, which the footer's observation counts let you check. See the [Quickstart](../getting-started/quickstart.md#4-estimate-without-forecasting) for a variance example.
