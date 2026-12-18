# Preprocessing

Preprocessing in this package follows two rules:

1. **Learned in each fit, from that fit's data only.** A transformation is part of a model: it is learned when the model is fitted and undone on its forecasts. In a cross-validation, each window learns it on its own training part, so it never sees the values it is judged on: no leakage, by construction.
2. **Separate, identifiable and reported.** Each transformation is a wrapper or a model with a `preprocessing` tag, and the report has a **Preprocessing** section that lists what was done before the selected model, or "None".

It applies to the **mean target only**. Returns are never preprocessed: no date is added and no value is filled, because an interpolated return would lower the measured variance. The variance report says "None: the returns are used as given (no date or value added or filled)."

## What is available

| Step | Where | When it applies |
|---|---|---|
| Missing dates added | `ExperimentDataset` (utilsforecast `fill_gaps`) | always for the mean, when a series has gaps in its dates |
| Missing values filled | [`Interpolated`][timecopilot.models.utils.preprocessing.Interpolated] wrapper, [`fill_missing`][timecopilot.models.utils.preprocessing.fill_missing] | automatically, around each model of one series, when `y` has missing values |
| Box-Cox transform | [`BoxCox`][timecopilot.models.utils.preprocessing.BoxCox] wrapper | `BoxCox(AutoARIMA())`, `BoxCox(AutoETS())`, `BoxCox(Theta())` in the default zoo; any model can be wrapped |
| Seasonal adjustment | [`MSTL`][timecopilot.models.stats.MSTL] model | in the default zoo, for seasonal series |

### Missing values

`fill_missing` fills `y` per series, from the data given and nothing else: linear interpolation in time between two observed values (`pandas.interpolate(method="time")`), the last observed value carried forward after the last observation, and the missing values before the first observation dropped. `Interpolated(model)` applies it in each fit and keeps the model's alias: it is how the model runs on a series with gaps, not another model. The periods with a missing value are not scored in the comparison.

### Box-Cox

```python
from timecopilot.models.stats import AutoARIMA
from timecopilot.models.utils.preprocessing import BoxCox

model = BoxCox(AutoARIMA())   # alias "AutoARIMABoxCox"
```

In each fit, the lambda of each series is chosen by Guerrero's method (coreforecast `LocalBoxCoxScaler`, as `forecast::BoxCox.lambda` in R), on the data of that fit only. The model forecasts the transformed series; the point forecast, the interval bounds and the quantiles are transformed back (the transform is monotone, so bounds and quantiles map to bounds and quantiles). The point forecast transformed back is the median, not the mean, of the forecast distribution. `y` must be positive: the wrapper is tagged `requires_positive` and is left out, with a note, on a series with zeros or negative values. The report gives the lambda of the last fit.

### Seasonal adjustment (MSTL)

statsforecast `MSTL` (Bandara, Hyndman and Bergmeir, 2021): in each fit, STL (LOESS) splits the series into seasonal components and the rest; AutoETS forecasts the seasonally adjusted series, and the last season of each seasonal component is added back. It needs a season length of at least 2 (`seasonal_only`).

## What is not done, and why

- **No automatic differencing**: the models that need it (ARIMA, VECM…) difference themselves, and the comparison would otherwise mix scales.
- **No outlier removal**: anomalies are reported, not removed; removing them would hide the events the user may care about.
- **No price-to-return conversion**: for the variance target the user gives returns; a warning flags series that look like prices.

## In the report

Form of the section for an AutoARIMA with Box-Cox selected on a series with two missing dates (the wrappers are listed from the outside in):

```text
## Preprocessing
2 missing date(s) inside the series added as missing values (utilsforecast fill_gaps).
y has 2 missing value(s); the periods with a missing value are not scored in the comparison.
AutoARIMABoxCox: missing values of y filled in each fit from the data of that fit only (linear interpolation in time between two observed values, the last observed value carried forward at the end).
AutoARIMABoxCox: Box-Cox transform of y (Guerrero's lambda, coreforecast), learned in each fit; the forecasts, bounds and quantiles are transformed back (lambda of the last fit: ...).
```

The lines are the actual texts of the code (`mean.preprocessing` and the `preprocessing` tags); the lambda depends on the data.
