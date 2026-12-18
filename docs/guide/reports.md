# Reports and LLM guards

The LLM drives the analysis, but it does not write the numbers. This page lists what the code writes, what the LLM may still write, and how its text is checked.

## Who writes what

| Field of `result.output` | Written by |
|---|---|
| `selected_model` | the LLM, checked by the code: it must be the lowest score, else the LLM is sent back |
| `is_better_than_seasonal_naive` | the code (score of the model against the baseline's) |
| `tsfeatures_analysis` | the code: features and tests of each series |
| `model_comparison` | the code: every score, the Diebold-Mariano tests, the MCS, the error tests |
| `reason_for_selection` | the code: score against the baseline, score after the choice, winner's-curse note |
| `model_details` | the code, when the model gives an estimated specification (coefficients, standard errors, p-values, residual tests); else the LLM, checked |
| `anomaly_analysis` | the code: number of anomalies (mean) or of VaR exceedances with Kupiec and Christoffersen p-values (variance) |
| `risk_analysis` (variance) | the code: parameters, persistence, half-life, sigma, VaR, ES |
| `forecast_analysis`, `user_query_response` | the LLM, checked |

## The guards

**Number guard.** Every number in the LLM's text fields is looked for in the sources: the tool results and the prompts, without the raw series (otherwise almost any number would match) and without the validator's own retry messages. A number found in no source, compared at the precision written, is unsupported:

- in `analyze`, the LLM is sent back with the list of unsupported numbers; on the last try, the sentences that hold them are removed;
- in `query`, the sentences are removed (a text answer cannot be retried), the layout is kept, and the answer ends with "(N sentence(s) removed: they quoted numbers that the tools did not return.)".

**Label guard (variance).** The variance forecast holds several quantities in its columns: the variance (`{model}`), the volatility (`{model}-sigma`), the VaR and the ES. A sentence that gives one of these numbers under the name of another quantity (for example a variance called a volatility) is sent back, then removed, with the note "(N sentence(s) removed: they gave a forecast number under the name of another quantity (variance, volatility, VaR, ES).)".

**Model checks.** The selected model must have been compared, must have been forecast, and must have the lowest score. The comparison always includes the models that are not optional, whatever the LLM names; the VaR backtest always checks the 99% VaR, whatever level the LLM passes.

**Clean state.** The tables of a previous run are cleared before each `analyze`: a tool the LLM skips gives `None`, not an old table.

## The report

`result.report` is markdown, written from the fields above:

=== "Mean"

    ```text
    # Forecast report: {model}
    ## Data
    ## Preprocessing
    ## Model comparison (MASE, lower is better)
    ## Selected model
    ## Estimated model
    ## Forecast
    ## Anomalies
    ```

=== "Variance"

    ```text
    # Volatility report: {model}
    ## Data and diagnostics
    ## Preprocessing
    ## Model comparison (QLIKE, lower is better)
    ## Selected model
    ## Forecast and risk
    ## VaR backtest
    ## Limits
    ```

When the target was resolved with a conflict (see [Targets](targets.md)), the report starts with the note. `result.output.prettify()` prints the same content in the terminal with rich tables.

## The plot

`result.plot()` returns a matplotlib figure:

- **mean**: the series, the forecast of the selected model with its interval, and the anomalies;
- **variance**: the returns as grey bars, the ±2σ band of the forecast and the backtest VaR with its exceedances.

`EstimationResult.plot()` and `plot_residuals()` draw the estimates and the residual diagnostics (see [Estimation](estimation.md)). In a query, "plot" requests go to the question agent's `plot_tool`, which displays the figure in a notebook.
