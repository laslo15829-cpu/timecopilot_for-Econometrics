# Changes in this fork

What TimeCopilot for Econometrics adds to upstream TimeCopilot v0.0.43 (commit 829a129), in the order the pull requests were merged into `main`. From PR 21 the distribution is `timecopilot-econometrics` (version 0.1.0); the import name stays `timecopilot`.

## PR 2 to PR 4: the variance target (2026-12-09)

- `supported_targets` class tag on every model; the targets `"mean"` and `"variance"`.
- `VolatilityForecaster` base class; `GARCH`, `EWMA` and `AutoGARCH` (arch).
- QLIKE metric; `target=` on `analyze` and `forecast` (sync and async).

## PR 5: variance output and model comparison (2026-12-09)

- Sigma, 99% VaR and ES from the estimated innovation law (arch distributions).
- Diebold-Mariano tests (dieboldmariano) and the Model Confidence Set (arch.bootstrap.MCS).
- Diagnostics before modelling (ARCH-LM, Ljung-Box, ADF, KPSS, Jarque-Bera); VaR backtest with Kupiec (vartests) and Christoffersen tests.
- The variance text fields are written by the code from the numbers.

## PR 6: GARCH family and LLM guards (2026-12-10)

- `GJRGARCH`, `TARCH`, `EGARCH`, `APARCH`, `FIGARCH`; `AutoGARCH` over 6 processes and 4 laws.
- Guards against invented numbers: run state cleared between runs, the baseline always compared, the selection checked by the code, the number guard on the agent's and the question agent's answers.

## PR 7: architecture (2026-12-10)

- The evaluation layer `timecopilot/evaluation/` (`targets.py`, `mean.py`, `variance.py`, `measures.py`): one workflow for every target, the target choosing its components from `TARGETS`.
- `VolatilityFit` as the whole contract between variance models and evaluation; one-day-ahead forecasts with daily re-estimation over a rolling window.

## PR 8 and PR 9: variance models (2026-12-10)

- `LogVarianceForecaster` (log(r²) envelope) and its statistical, machine learning, neural and foundation versions.
- `HARCH`, `MIDASHyperbolic`, `RiskMetrics2006`, `ConstantVariance` (arch), `StochVol` (statsmodels).
- Target read from the query; markdown report attached to the result; selection and backtest periods separated.
- Every variance model a default candidate (`DEFAULT_VARIANCE_MODELS`).

## PR 10: speed (2026-12-11)

- `optional` tag: the arch and statistical models are always compared; machine learning, neural and foundation models are added by the LLM within `time_budget`.
- Auto machine learning models: one hyperparameter search, then a re-estimation every 20 days; neural models with early stopping.
- Auto models keep a constant specification (chosen once, coefficients re-estimated).
- Leak of the RiskMetrics2006 backcast fixed.

## PR 11: econometrics (2026-12-12)

- Target detection with a warning on conflicts; inference (standard errors, p-values) in `VolatilityFit`.
- The mean target at the level of the variance: rolling cross-validation, MASE, DM, MCS, out-of-sample anomalies, report written by the code.
- `ARGARCH`, `HARGARCH`, `GARCHInMean`.
- Exogenous regressors end to end (`X_df` or lag by `h`); `SARIMAX`, `ARDL`, `UnobservedComponentsX`; `VAR`, `VECM`, `VARMA`, `DynamicFactor`; Granger tests.
- `TimeCopilot.estimate` (no LLM), the `exogenous` tag and the Toda-Yamamoto test (PR 11b).

## PR 12: residual analysis and causal estimators (2026-12-12)

- `Residuals` contract; residual tests of every fit; forecast-error tests (bias, Mincer-Zarnowitz; calibration for the variance).
- Input tests: unit roots (arch), Bai-Perron breaks (ruptures), VIF, Johansen.
- `EstimationResult.academic_table()`, `plot()`, `plot_residuals()`; robust p-values; ARDL long-run multipliers.
- `Design`; `PanelFE`, `IV2SLS`, `OLSX` (marginal effects), `DoubleMLPLR` (sensitivity), `LinearDMLCATE`.
- Label guard (variance quantities); VaR backtest always at 99%.

## PR 14: notes (2026-12-12)

- `TargetSpec.mislabelled`; the identifying `assumption` tag; parameters at a bound (`VolatilityFit.at_bound`); AutoETS inference text.

## PR 15: preprocessing (2026-12-12)

- Mean model tiers (always compared and optional) and `result.plot()` for both targets.
- `BoxCox` wrapper (Guerrero's lambda, coreforecast) and `MSTL`; `requires_positive` and `seasonal_only` tags.
- Missing dates and values for the mean only (`Interpolated`, `fill_missing`, `fill_gaps`); returns never filled.
- The report's Preprocessing section.
- Anomaly windows on short annual series; Prophet intervals restored.

## PR 21: reliability (2026-12-19)

- CI that runs on the fork: ruff, mypy and the tests without the foundation models on Python 3.10 and 3.13 for every pull request; the jobs that need secrets run on demand. mypy 0. `pytest-timeout`.
- Tests broken on `main` repaired; a wrapped Auto model (`AutoARIMABoxCox`) now takes the regressors that its model takes.
- Variance: days in fallback (failed estimation) counted per model and shown; a model over 5% is not ranked. Short series compared on several windows of h days, with Diebold-Mariano and MCS, and the report says the protocol changed.
- The last try of the LLM: the code selects the lowest score itself, and the report says so.
- `StochVol`: Duan's smearing instead of the constant of the normal law. Known limit: on GARCH returns with t(6) errors (seeded test, 90 forecasts) its forecasts remain about 14% above those of the true model (r²/forecast 0.86 of GARCH's).
- Guards (`timecopilot/guards.py`): a number with decimals must be bound to the tool result that names what the sentence names; numbers in words are checked; verdict words (significant, stationary...) are refused in the LLM's texts, and every test result is stated by rule from its p-value ("H0 rejected at 5%").
- `timecopilot/report.py` and `timecopilot/guards.py` split out of `agent.py`.
- `EvalConfig`: windows, test days, time budgets (7 minutes for each target, the mean included) and the threshold of failed estimations in one object; `result.config`.
- Distribution `timecopilot-econometrics` 0.1.0 and its PyPI release workflow; `black` moved to the dev dependencies.

## PR 22: CI on the fork and version 0.1.1 (2026-12-19)

- First CI run on the fork: ruff, mypy and the type stubs added to the dev dependencies; tests that counted the Python 3.11+ foundation models or needed IPython now pass on Python 3.10.
- README: CI, PyPI and licence badges; the logo is linked by its full address so that it shows on PyPI.
- Version 0.1.1 (0.1.0 was published on PyPI on 2026-12-19 from the tag `v0.01`).

## PR 23: numeric series ids (2026-12-19)

- A CSV whose series ids are numbers (0, 1...) made `analyze` and the `timecopilot forecast` command fail on both targets: the ids were averaged with the scores as if they were a model, and the validator then asked for the model `unique_id`. The ids are now dropped before the scores are averaged (`measures.per_metric`).
- `tests/test_cli.py`: the command run on CSV files with a scripted LLM, mean and variance targets.

## Optional models for the level (2026-12-28)

- The machine learning, neural and foundation models are in `DEFAULT_MODELS`: the LLM adds some of them to the comparison of the mean, within the time budget (7 minutes), as for the variance. TimeGPT and TabPFN, which need an account, are not.
- `TimesFM(...)` kept the class of foundationforecast, without the tags of the zoo, and could not be used in `TimeCopilot`; fixed.
- An optional model that fails no longer stops the analysis: it is named in the report with its error.
- The machine learning and neural models search their hyperparameters once per cross-validation (`SearchOnce`), not in every window. In the default list, the neural models use a short search (`quick()`).
- Anomalies with a selected model that gives no intervals (machine learning, neural): the bounds come from its out-of-sample errors.
- The optional models of both targets run in a new process (`evaluation/process.py`) that does not run the user's script again: no `if __name__ == "__main__"` needed.
- `estimate` without `models=` leaves the optional models out for the mean too, as for the variance.
