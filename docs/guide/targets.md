# Targets

A target is what the agent forecasts. The fork has two:

| | `"mean"` | `"variance"` |
|---|---|---|
| Forecasts | the level of `y` | the conditional variance of `y`, with sigma, the 99% VaR and ES |
| `y` holds | levels (prices, quantities, rates, indices…) | returns, preferably in percent |
| Metric | MASE (mean absolute scaled error) | QLIKE (quasi-likelihood loss of a variance forecast) |
| Baseline | SeasonalNaive | EWMA (RiskMetrics) |
| Models | every model whose `supported_targets` holds `"mean"` | every model whose `supported_targets` holds `"variance"` |
| Missing dates and values | added and filled for the models, reported | never filled (an interpolated return would lower the variance) |
| Default time budget for optional models | 7 minutes | 7 minutes |
| Guide | [Mean target](mean.md) | [Variance target](variance.md) |

## Choosing the target

```python
tc.analyze(df, target="variance")                  # explicit
tc.analyze(df, query="forecast the volatility")     # from the query's words
tc.analyze(df)                                      # "mean"
```

The target is resolved in this order:

1. the `target` argument (`ValueError` if it is neither `"mean"` nor `"variance"`);
2. the words of the query, by a fixed rule: volatility, variance, GARCH, value at risk, expected shortfall or VaR select the variance (when exactly one target's words appear);
3. the LLM's reading of the query (the same LLM call that extracts `freq`, `h` and `seasonality`);
4. `"mean"`.

When two of these readings name different targets, the first one wins, a warning names the conflict (for example "Target 'mean' taken from the target argument, but the query's keywords names 'variance'"), and the report starts with that note.

## Prices or returns?

The variance target expects returns. When a series looks like prices (all values positive and a first-order autocorrelation above 0.9), the agent warns and names the series; it does not convert them. Compute the returns yourself, for example `100 * prices.pct_change()` or `100 * np.log(prices).diff()`.

## One workflow, two specs

Both targets run the same workflow; what differs is read from the `TargetSpec` of the target in `TARGETS` (`timecopilot/evaluation/targets.py`). The agent, the dataset parser and the command line never test the target name. Adding a target means adding one module (like `mean.py` or `variance.py`) and one entry in `TARGETS`. See [Architecture](architecture.md).
