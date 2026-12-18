# Exogenous regressors

Every column of `df` other than `unique_id`, `ds` and `y` is an exogenous regressor.

```python
import pandas as pd
from statsmodels.datasets import macrodata

data = macrodata.load_pandas().data
df = pd.DataFrame(
    {
        "unique_id": "US",
        "ds": pd.period_range("1959Q1", periods=len(data), freq="Q").to_timestamp(),
        "y": data["realcons"].diff(),
        "income": data["realdpi"].diff(),
    }
).dropna()
```

## Which models use them

The models tagged `exogenous` receive the exogenous columns: AutoARIMA (and its Box-Cox variant), SARIMAX, ARDL, UnobservedComponentsX, VAR, VECM, VARMA, DynamicFactor and the panel and causal estimators. The other models see `y` only. The comparison text names the models that used them. The variance models take no regressors (arch puts regressors in the mean only).

## Forecasting with regressors: `X_df` or lags

A forecast of `h` periods needs the regressors over those `h` periods.

- **With `X_df`**: you give their future values, one row per series and future date, with `unique_id`, `ds` and every exogenous column (exactly the `h` periods after the end of each series; `ValueError` otherwise). Use it for values known in advance: calendar effects, policy dates, scenarios.
- **Without `X_df`**: each exogenous column is **lagged by `h` periods**, so the model uses the regressor `h` periods earlier, which is known over the whole horizon. The note says so, and the first `h` rows of each series are lost.

```python
from timecopilot import TimeCopilot

tc = TimeCopilot(llm="openai:gpt-4o-mini")

# a scenario for income over the next 4 quarters: its last value repeated
last = df["ds"].max()
future_income = pd.DataFrame(
    {
        "unique_id": "US",
        "ds": pd.date_range(last, periods=5, freq="QS")[1:],
        "income": df["income"].iloc[-1],
    }
)
result = tc.analyze(df, h=4, freq="QS", X_df=future_income)  # income given
result = tc.analyze(df, h=4, freq="QS")  # income lagged by 4 quarters
```

## Granger causality

With exogenous columns, the comparison text gives, per series and column, two Granger tests of "x does not cause y", computed on the history:

- the **standard test** (statsmodels VAR `test_causality`, F form), lag order by AIC up to Schwert's maximum lag, on the differences when the ADF test does not reject a unit root in either series;
- the **Toda-Yamamoto** test (1995): a VAR in levels with p + d_max lags, and a Wald test on the first p lags of x only; valid whatever the orders of integration and cointegration.

## In `estimate`

`estimate` uses the columns as **contemporaneous** regressors (no lag: nothing is forecast). See [Estimation](estimation.md).
