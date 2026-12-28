# Compute time

Every guide states its compute time at the top; this page gathers the measurements and what drives them. Times are wall-clock, without the LLM calls (which add from seconds to a minute per analysis, depending on the provider).

## Measured times

| Task | Data | Machine | Time |
|---|---|---|---|
| `estimate`: ARDL, SARIMAX | 202 quarterly points (statsmodels macrodata) | cloud CPU, 4 cores | about 2 s |
| `estimate`: GARCH, GJRGARCH, EGARCH | 5,030 daily returns (arch S&P 500) | cloud CPU, 4 cores | under 1 s |
| `estimate`: PanelFE, OLSX | 11 firms × 20 years (Grunfeld) | cloud CPU, 4 cores | about 5 s |
| Mean comparison: the 19 models always compared on one series (5 windows) | 144 monthly points (AirPassengers) | cloud CPU, 4 cores | about 5 s |
| Full variance analysis with Gemini: the models always compared, VaR backtest | about 20 years of CAC 40 daily returns | Google Colab, 1 CPU core | 8 to 12 min |
| Variance comparison of the arch and statistical models before the speed-up of the Auto models (historical) | idem | Google Colab T4 | about 16 min, of which AutoARIMAVol about 10 min |

## What drives the time

**Mean target.** Each model is fitted once per cross-validation window (5 windows) and once for the forecast; Auto models choose their specification once, then only re-estimate coefficients. The anomaly detection refits the selected model over rolling windows of one season. Optional models: machine learning models run an Optuna search; neural models train 3 trials of 200 to 300 steps, then once per window; foundation models download their weights at first use, and are faster on a GPU. They run one after the other within `time_budget` (7 minutes by default), which also covers the anomaly detection of an optional model; the final fit of the selected model comes on top.

**Variance target.** Every model is re-estimated every day over 250 selection days and 250 backtest days (about 500 estimations per model), which dominates. The arch models take milliseconds per fit; StochVol and the statistical log(r²) models take longer. Optional models run within `time_budget` (default 7 minutes, on top of the required models), in separate processes stopped at the deadline:

```python
tc = TimeCopilot(llm="openai:gpt-4o-mini", time_budget=120)            # 2 minutes
tc = TimeCopilot(llm="openai:gpt-4o-mini", time_budget=float("inf"))   # no limit
```

**Estimation.** One fit per model on all the data, plus the residual and input tests: seconds, except the double machine learning estimators (random forests with cross-fitting) and the wild cluster bootstrap (9,999 draws).

## Making it faster

- Pass `models=[...]` to `estimate`, or a smaller `forecasters=[...]` to `TimeCopilot`.
- For the variance, a shorter history shortens nothing (the 500 evaluation days are fixed); fewer models do.
- Use a GPU for the foundation models; on CPU, leave them optional.
