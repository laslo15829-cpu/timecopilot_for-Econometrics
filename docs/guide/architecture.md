# Architecture

How the package is organised, the contracts between its layers, and how to extend it. Read [Introduction](../getting-started/introduction.md#architecture) first for the overview.

## Layers

| Layer | Modules | Knows about |
|---|---|---|
| Agent | `timecopilot/agent.py`, `timecopilot/_cli.py` | the LLM, the tools, `get_target`, the models' aliases |
| Dataset | `timecopilot/utils/experiment_handler.py` | parsing `df`, `freq`, `h`, `seasonality`, the target, the exogenous columns |
| Evaluation | `timecopilot/evaluation/` | datasets, models (through their contract and tags), statistics; nothing of the agent or the LLM |
| Engine | `timecopilot/forecaster.py` (`TimeCopilotForecaster`, from foundationforecast) | forecasting and cross-validating a list of models |
| Models | `timecopilot/models/` | their own packages; nothing of the evaluation |

## `TargetSpec`

`TARGETS` in `timecopilot/evaluation/targets.py` maps each target name to a frozen `TargetSpec`. Everything that depends on the target is a field:

| Field | Mean | Variance |
|---|---|---|
| `metric`, `baseline`, `make_baseline` | `"MASE"`, `"SeasonalNaive"` | `"QLIKE"`, `"EWMA"` |
| `diagnose` | `None` (tests are in `compare`) | ARCH-LM, Ljung-Box, ADF, KPSS, Jarque-Bera |
| `check_input` | nothing | warning for series that look like prices |
| `score` | MASE | QLIKE |
| `compare` | rolling cross-validation, DM, MCS, error tests | one-day-ahead forecasts, DM, MCS, calibration |
| `forecast` | point forecast and intervals | variance, sigma, VaR, ES, fits |
| `detect` | out-of-sample interval anomalies | VaR backtest |
| `factual_text`, `report`, `plot` | texts, markdown report, figure | idem |
| `keywords` | `""` | regex of volatility, variance, GARCH, VaR, expected shortfall |
| `history` | the data before the first window | the returns before the evaluation days |
| `instructions`, `query_note` | added to the LLM prompts | idem |
| `compare_required` | `True` | `True` |
| `time_budget` | `None` | 7 minutes |
| `estimate` | `mean.estimate` (with input tests) | `variance.estimate` (no regressors) |
| `complete_dates` | `True` | `False` |
| `preprocessing` | dates and values filled, wrappers' tags | "None" |
| `mislabelled` | no check | label guard |

## The `Forecaster` contract

Every model subclasses `timecopilot.models.utils.forecaster.Forecaster` (which extends foundationforecast's) and implements `forecast(df, h, freq, level=None, quantiles=None)`. Optional methods:

| Method | Default | Overridden by |
|---|---|---|
| `cross_validation(df, h, freq, n_windows, step_size, level)` | engine's | — |
| `fixed_specification(y, X=None)` | returns `self` | Auto models: choose once, return a copy whose specification is fixed |
| `estimate(df, h, freq=None, design=None)` | `None` (no inference) | econometric, variance, panel, ML models: a table with `INFERENCE_COLUMNS` (`unique_id`, `term`, `estimate`, `std_error`, `pvalue`, `kind`) |
| `residuals()` | `{}` | models with in-sample residuals: a `Residuals` per series |
| `inference_text()` | `""` | the coefficients after a forecast, for the report's "Estimated model" |

The variance models subclass `VolatilityForecaster`, whose whole contract with the evaluation is `forecast`, `fits_` (one `VolatilityFit` per series: `params`, `dist`, `persistence`, `std_errors`, `pvalues`, `mean_forecast`, `at_bound`) and `one_step_variance(y, n_test)`. Subclasses implement `_forecast_variance(y, h)` and set `self._last_fit`. `LogVarianceForecaster` turns any model of the level into a variance model through log(r²).

## Forecaster tags

Class attributes read by the evaluation; it never lists model names.

| Tag | Default | Meaning |
|---|---|---|
| `supported_targets` | `{"mean"}` | the targets the model serves; written explicitly in every variance class |
| `optional` | `False` | `True`: compared only when the LLM names it (ML, neural, foundation, ensembles) |
| `forecasts` | `True` | `False`: estimate only (panel and causal estimators) |
| `exogenous` | `False` | takes the exogenous columns |
| `multivariate` | `False` | models the series of a panel jointly |
| `panel` | `False` | reads the series as units of a panel |
| `needs_design` | `False` | needs `design=Design(...)` |
| `selects_specification` | `False` | chooses a specification once (`fixed_specification`) |
| `requires_positive` | `False` | needs `y > 0` (Box-Cox) |
| `seasonal_only` | `False` | needs a season length of at least 2 (MSTL) |
| `preprocessing` | `""` | the text of the transformation it learns in each fit, for the report |
| `assumption` | `""` | the identifying assumption stated in the notes (DML) |

## Adding a model

1. Subclass `Forecaster` (or `VolatilityForecaster` for the variance) in the module of its family, wrapping a maintained package.
2. Set its tags explicitly, at least `supported_targets`.
3. Implement `forecast`; add `fixed_specification`, `estimate`, `residuals` and `inference_text` when the package gives them.
4. Add it to `DEFAULT_MODELS` or `DEFAULT_VARIANCE_MODELS` in `agent.py` if it should be used by default, and to the model hub and API pages.
5. Add its tests; `tests/test_mean_target_regression.py` freezes the default lists and the output schema, and `tests/test_architecture.py` checks the layering.

## Adding a target

Write one module beside `mean.py` and `variance.py` with the components of the table above, and add one entry to `TARGETS`. The agent, the dataset parser and the command line need no change.

## Rules of the code

- Standard methods from maintained packages only; no R; no hand-written estimator where a package exists.
- No hard-coded values or dates: constants are named, with their source.
- English only in the package (code, messages, tests).
- Every number shown to the user is computed by the code.
- No leakage: specifications, transformations and diagnostics use only the data before each evaluation window.
