# Multivariate models

When `df` holds at least two series observed on the same dates, the models tagged `multivariate` model them jointly: VAR, VECM and DynamicFactor are always compared, VARMA is available on request. With one series, or series on different dates, they are left out with a note.

```python
import pandas as pd
from statsmodels.datasets import macrodata

data = macrodata.load_pandas().data
ds = pd.period_range("1959Q1", periods=len(data), freq="Q").to_timestamp()
df = pd.concat(
    [
        pd.DataFrame({"unique_id": "consumption", "ds": ds, "y": data["realcons"]}),
        pd.DataFrame({"unique_id": "income", "ds": ds, "y": data["realdpi"]}),
    ]
)
```

## Models

| Model | Specification, chosen once on the history of all the series | Inference |
|---|---|---|
| VAR | lag order by AIC up to Schwert's maximum lag, capped at what statsmodels can estimate; in levels (consistent with or without unit roots: Sims, Stock and Watson, 1990) | OLS coefficients per equation, Portmanteau whiteness test |
| VECM | lag order of the differences by AIC, then the cointegration rank by Johansen's trace test at 5% (constant in the data); rank 0 is a VAR in differences, full rank a stationary VAR | loading (`ec1`), lagged differences (`L1.x`), cointegrating vector (`beta.x`) |
| DynamicFactor | one common factor following an AR(1), on the standardized series | maximum likelihood |
| VARMA | VARMA(p, 1), p by AIC; not default (slow, not identified in general) | maximum likelihood |

The exogenous columns enter as regressors (VARX): one column per variable when every series has the same values, one per variable and series otherwise.

## Tests

- **Granger causality** of every ordered pair of series ("b does not cause a"), standard and Toda-Yamamoto, in the comparison text.
- In `estimate`: **Johansen**'s cointegration rank by the trace and maximum eigenvalue tests at 5%, and the residual tests of each equation, named `"equation: test"`.

## Cross-validation

The specification is chosen once on the history of all the series side by side; in each window only the coefficients are re-estimated. The MASE is computed per series as for the other models, so the multivariate models are ranked with the univariate ones.
