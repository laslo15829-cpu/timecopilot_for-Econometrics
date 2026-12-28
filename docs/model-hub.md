# Model hub

All the models of TimeCopilot for Econometrics, by family. One zoo serves both targets: each model declares the targets it supports (`supported_targets`) and what it can do with class tags, which the evaluation reads (see [Architecture](guide/architecture.md#forecaster-tags)).

## How the models are used

| Column | Meaning |
|---|---|
| **Default** | in `DEFAULT_MODELS` (mean) or `DEFAULT_VARIANCE_MODELS` (variance), the zoo of `TimeCopilot()` |
| **Always compared** | not `optional`: compared in every analysis of its target, whatever the LLM asks |
| **Optional** | compared only when the LLM (or the query) names it, within `time_budget` |
| **Estimate only** | `forecasts=False`: runs in `TimeCopilot.estimate`, never in the forecast comparison |

A model is left out of a comparison, with a note in the report, when it cannot run on the data: models tagged `requires_positive` on a series with zeros or negative values, models tagged `seasonal_only` on a series without season, `multivariate` models without at least two series observed on the same dates.

Every model can also be used without the agent, through [`TimeCopilotForecaster`][timecopilot.forecaster.TimeCopilotForecaster] or its own `forecast`, `cross_validation` and `estimate` methods:

```python
import pandas as pd
from timecopilot.forecaster import TimeCopilotForecaster
from timecopilot.models.econometrics import ARDL, SARIMAX
from timecopilot.models.stats import AutoARIMA, SeasonalNaive

df = pd.read_csv(
    "https://timecopilot.s3.amazonaws.com/public/data/air_passengers.csv",
    parse_dates=["ds"],
)
tcf = TimeCopilotForecaster(models=[AutoARIMA(), SeasonalNaive(), SARIMAX(), ARDL()])
fcst_df = tcf.forecast(df=df, h=12, level=[95])
cv_df = tcf.cross_validation(df=df, h=12, n_windows=4)
```

---

## Mean target

### Statistical models (statsforecast)

All default and always compared. The Auto models choose their specification once, on the history before the first evaluation window, then only re-estimate their coefficients (`selects_specification`).

| Model | What it is | Tags |
|---|---|---|
| [ADIDA](api/models/stats.md#timecopilot.models.stats.ADIDA) | aggregate-disaggregate intermittent demand | |
| [AutoARIMA](api/models/stats.md#timecopilot.models.stats.AutoARIMA) | ARIMA, order by Hyndman-Khandakar | `exogenous`, `selects_specification` |
| [AutoCES](api/models/stats.md#timecopilot.models.stats.AutoCES) | complex exponential smoothing | `selects_specification` |
| [AutoETS](api/models/stats.md#timecopilot.models.stats.AutoETS) | exponential smoothing state space, chosen by AICc | `selects_specification` |
| [CrostonClassic](api/models/stats.md#timecopilot.models.stats.CrostonClassic) | Croston's intermittent demand method | |
| [DynamicOptimizedTheta](api/models/stats.md#timecopilot.models.stats.DynamicOptimizedTheta) | optimised Theta method | |
| [HistoricAverage](api/models/stats.md#timecopilot.models.stats.HistoricAverage) | mean of the history | |
| [IMAPA](api/models/stats.md#timecopilot.models.stats.IMAPA) | intermittent multiple aggregation | |
| [SeasonalNaive](api/models/stats.md#timecopilot.models.stats.SeasonalNaive) | last season repeated; **baseline of the mean** | |
| [Theta](api/models/stats.md#timecopilot.models.stats.Theta) | Theta method | |
| [ZeroModel](api/models/stats.md#timecopilot.models.stats.ZeroModel) | forecasts zero | |
| [Prophet](api/models/prophet.md#timecopilot.models.prophet.Prophet) | additive trend and seasonality (Meta's Prophet) | |

### Preprocessing learned in each fit

Default and always compared where they apply. Each transformation is learned on the data of each fit only, and undone on the forecasts. See [Preprocessing](guide/preprocessing.md).

| Model | What it is | Tags |
|---|---|---|
| [MSTL](api/models/stats.md#timecopilot.models.stats.MSTL) | STL seasonal adjustment (statsforecast MSTL), then AutoETS on the adjusted series | `seasonal_only` |
| [BoxCox(AutoARIMA)](api/preprocessing.md#timecopilot.models.utils.preprocessing.BoxCox), alias `AutoARIMABoxCox` | AutoARIMA on the Box-Cox transform, lambda by Guerrero's method (coreforecast) | `requires_positive` |
| BoxCox(AutoETS), alias `AutoETSBoxCox` | idem with AutoETS | `requires_positive` |
| BoxCox(Theta), alias `ThetaBoxCox` | idem with Theta | `requires_positive` |
| [Interpolated(model)](api/preprocessing.md#timecopilot.models.utils.preprocessing.Interpolated) | wraps a model of one series when `y` has missing values (added automatically) | |

### Econometric models of one series (statsmodels)

Default and always compared. They take exogenous regressors, give coefficients with standard errors and p-values, and the report shows them in "Estimated model". See [Exogenous regressors](guide/exogenous.md).

| Model | What it is | Specification chosen once by |
|---|---|---|
| [SARIMAX](api/models/econometrics.md#timecopilot.models.econometrics.SARIMAX) | regression with seasonal ARIMA errors, maximum likelihood | AutoARIMA (Hyndman-Khandakar), with the regressors |
| [ARDL](api/models/econometrics.md#timecopilot.models.econometrics.ARDL) | autoregressive distributed lags; long-run multipliers by `UECM.from_ardl` | BIC (`ardl_select_order`) up to Schwert's maximum lag |
| [UnobservedComponentsX](api/models/econometrics.md#timecopilot.models.econometrics.UnobservedComponentsX) | Harvey's basic structural model: local linear trend, stochastic seasonal, regressors | fixed specification |

### Multivariate models (statsmodels)

Default and always compared when the data hold at least two series observed on the same dates: the series are modelled jointly. See [Multivariate models](guide/multivariate.md).

| Model | What it is | Specification chosen once by |
|---|---|---|
| [VAR](api/models/econometrics.md#timecopilot.models.econometrics.VAR) | vector autoregression in levels (VARX with regressors) | AIC up to Schwert's maximum lag |
| [VECM](api/models/econometrics.md#timecopilot.models.econometrics.VECM) | vector error correction | lags by AIC, rank by Johansen's trace test at 5% |
| [DynamicFactor](api/models/econometrics.md#timecopilot.models.econometrics.DynamicFactor) | one common AR(1) factor on the standardized series | fixed specification |
| [VARMA](api/models/econometrics.md#timecopilot.models.econometrics.VARMA) | VARMA(p, 1) by maximum likelihood (VARMAX). **Not default**: slow, often not identified | p by AIC |

### Panel and causal estimators

Default, **estimate only** (`forecasts=False`). Those tagged `needs_design` need `design=Design(...)`. See [Causal and panel estimators](guide/causal.md).

| Model | What it is | Package |
|---|---|---|
| [PanelFE](api/models/panel.md#timecopilot.models.panel.PanelFE) | two-way fixed effects; clustered, Driscoll-Kraay and wild cluster bootstrap inference | linearmodels, wildboottest |
| [IV2SLS](api/models/panel.md#timecopilot.models.panel.IV2SLS) | two-stage least squares with weak-instrument, endogeneity and over-identification tests | linearmodels, ivmodels |
| [OLSX](api/models/panel.md#timecopilot.models.panel.OLSX) | OLS with interactions; AME, MEM and conditional slopes | statsmodels, marginaleffects |
| [DoubleMLPLR](api/models/panel.md#timecopilot.models.panel.DoubleMLPLR) | double machine learning, partially linear model; sensitivity analysis | DoubleML |
| [LinearDMLCATE](api/models/panel.md#timecopilot.models.panel.LinearDMLCATE) | heterogeneous effect along moderators | EconML |

### Machine learning, neural and foundation models

Default and optional: in `DEFAULT_MODELS`, compared only when the LLM or the query names them, one after the other within the time budget (7 minutes by default). A model that fails, or that the budget stops, is named in the report. Their hyperparameters are searched once, on the data before the first window. Not in `DEFAULT_MODELS`: MedianEnsemble, TimeGPT and TabPFN (these two need an account); pass them in `forecasters=`.

**Machine learning** (mlforecast, hyperparameters searched with Optuna): [AutoCatboost](api/models/ml.md#timecopilot.models.ml.AutoCatboost), [AutoElasticNet](api/models/ml.md#timecopilot.models.ml.AutoElasticNet), [AutoLasso](api/models/ml.md#timecopilot.models.ml.AutoLasso), [AutoLGBM](api/models/ml.md#timecopilot.models.ml.AutoLGBM), [AutoLinearRegression](api/models/ml.md#timecopilot.models.ml.AutoLinearRegression), [AutoRandomForest](api/models/ml.md#timecopilot.models.ml.AutoRandomForest), [AutoRidge](api/models/ml.md#timecopilot.models.ml.AutoRidge), [AutoXGBoost](api/models/ml.md#timecopilot.models.ml.AutoXGBoost). In `estimate`, they give permutation importances instead of coefficients.

**Neural** (neuralforecast; the default list uses them with `quick()`, a search of 3 trials of a small network): [AutoDeepAR](api/models/neural.md#timecopilot.models.neural.AutoDeepAR), [AutoNBEATS](api/models/neural.md#timecopilot.models.neural.AutoNBEATS), [AutoNHITS](api/models/neural.md#timecopilot.models.neural.AutoNHITS), [AutoPatchTST](api/models/neural.md#timecopilot.models.neural.AutoPatchTST), [AutoTFT](api/models/neural.md#timecopilot.models.neural.AutoTFT).

**Ensemble**: [MedianEnsemble](api/models/ensembles.md#timecopilot.models.ensembles.median.MedianEnsemble).

#### Foundation models

TimeCopilot provides a unified interface to state-of-the-art foundation models for time series forecasting. These models are designed to handle a wide range of forecasting tasks, from classical seasonal patterns to complex, high-dimensional data. Below you will find a list of all available foundation models, each with a dedicated section describing its API and usage.

- [Chronos](api/models/foundation/models.md#timecopilot.models.foundation.chronos) ([arXiv:2403.07815](https://arxiv.org/abs/2403.07815))
- [CIProto](api/models/foundation/models.md#timecopilot.models.foundation.ciproto) ([`ContinuousIntelligence/ci-proto`](https://huggingface.co/ContinuousIntelligence/ci-proto); requires the `ci-proto` extra, `pip install "timecopilot[ci-proto]"`) — ~167M parameters, native quantiles 0.1–0.9, 16,384-step context (known-future `X_df` is available through `foundationforecast`); [ci-proto Code and Model Licence](https://github.com/continuousintelligence/ci/blob/main/LICENCE). Uses ci-proto, released by Continuous Intelligence. Continuous Intelligence does not endorse or approve this product or service.
- [FlowState](api/models/foundation/models.md#timecopilot.models.foundation.flowstate) ([arXiv:2508.05287](https://arxiv.org/abs/2508.05287)) 
- [Kumo](api/models/foundation/models.md#timecopilot.models.foundation.kumo) ([Kumo-TS](https://github.com/NVIDIA/Kumo-TS), [`nvidia/Kumo-Forecast`](https://huggingface.co/nvidia/Kumo-Forecast)) — point forecasts only (intervals need `prediction_intervals=ConformalIntervals(...)` from `foundationforecast`); 512-step context, 72-step native horizon with autoregressive rollout; Apache-2.0
- [Moirai](api/models/foundation/models.md#timecopilot.models.foundation.moirai) ([arXiv:2402.02592](https://arxiv.org/abs/2402.02592))
- [PatchTST-FM](api/models/foundation/models.md#timecopilot.models.foundation.patchtst_fm) ([arXiv:2602.06909](https://arxiv.org/abs/2602.06909); `ibm-research/patchtst-fm-r1` [NC](https://huggingface.co/ibm-research/patchtst-fm-r1), `ibm-granite/granite-timeseries-patchtst-fm-r1`, `ibm-granite/granite-timeseries-patchtst-fm-r2`) — Python 3.11–3.13
- [Simons](api/models/foundation/models.md#timecopilot.models.foundation.simons) ([Simons-25M/60M/178M/297M](https://huggingface.co/collections/abel-lab/simons-1-6ae3d4ce9705938e293c52dd); requires `simons-forecasting>=0.1.3`) — nine native quantiles (0.1–0.9), 16,384-step context for 25M/60M and 32,768 for 178M/297M (known-future `X_df` is available through `foundationforecast`); [OpenMDW-1.1](https://huggingface.co/abel-lab/Simons-297M/blob/main/LICENSE) weights
- [Sundial](api/models/foundation/models.md#timecopilot.models.foundation.sundial) ([arXiv:2502.00816](https://arxiv.org/pdf/2502.00816))
- [T0](api/models/foundation/models.md#timecopilot.models.foundation.t0) ([t0-alpha](https://huggingface.co/theforecastingcompany/t0-alpha), [t0-beta](https://huggingface.co/theforecastingcompany/t0-beta), [t0-gamma](https://huggingface.co/theforecastingcompany/t0-gamma); requires `tfc-t0[torch]>=0.6.0`) — Python 3.11–3.13
- [Tabby](api/models/foundation/models.md#timecopilot.models.foundation.tabby) ([arXiv:2609.13956](https://arxiv.org/abs/2609.13956), [`paris-noah/Tabby`](https://huggingface.co/paris-noah/Tabby)) — 99 native quantiles (0.01–0.99); `trust_remote_code`; [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
- [TabPFN](api/models/foundation/models.md#timecopilot.models.foundation.tabpfn) ([arXiv:2501.02945](https://arxiv.org/abs/2501.02945); TabPFN-2 default, TabPFN-3 via `model_path`; [NC license](https://docs.priorlabs.ai/models))
- [Tafsut](api/models/foundation/models.md#timecopilot.models.foundation.tafsut) ([GitHub](https://github.com/Tafsut-FM/tafsut))
- [TiRex / TiRex-2](api/models/foundation/models.md#timecopilot.models.foundation.tirex) ([arXiv:2505.23719](https://arxiv.org/abs/2505.23719), [arXiv:2607.01204](https://arxiv.org/abs/2607.01204))
- [TimeGPT](api/models/foundation/models.md#timecopilot.models.foundation.timegpt) ([arXiv:2310.03589](https://arxiv.org/abs/2310.03589))
- [TimeH2O](api/models/foundation/models.md#timecopilot.models.foundation.timeh2o) ([timeh2o-v1](https://huggingface.co/h2oai/timeh2o-v1), [timeh2o-v1-tiny](https://huggingface.co/h2oai/timeh2o-v1-tiny); requires `h2ofm>=0.43.0`) — Python 3.12+; gated, non-commercial weights (`HF_TOKEN`)
- [TimesFM](api/models/foundation/models.md#timecopilot.models.foundation.timesfm) ([arXiv:2310.10688](https://arxiv.org/abs/2310.10688); [3.0 license](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE))
- [Timestral](api/models/foundation/models.md#timecopilot.models.foundation.timestral) ([Timestral-5M/28M/123M/209M](https://huggingface.co/collections/mistralai/timestral); requires `timecopilot-timestral>=0.1.0`) — Modified MIT weights (revenue cap)
- [Toto](api/models/foundation/models.md#timecopilot.models.foundation.toto) ([arXiv:2505.14766](https://arxiv.org/abs/2505.14766))



---

## Variance target

`y` holds returns. Every variance model is a `VolatilityForecaster`: it forecasts the conditional variance, keeps a `VolatilityFit` per series (parameters, innovation law, persistence, standard errors) and gives one-day-ahead forecasts re-estimated every day for the comparison. See [Variance target](guide/variance.md).

### arch and statsmodels models

Default and always compared. Parameters by maximum likelihood with standard errors and p-values (except the models whose parameters are set: EWMA, RiskMetrics2006).

| Model | What it is |
|---|---|
| [GARCH](api/models/stats.md#timecopilot.models.stats.GARCH) | GARCH(1,1) |
| [GJRGARCH](api/models/stats.md#timecopilot.models.stats.GJRGARCH) | GJR-GARCH: asymmetric reaction to negative returns |
| [TARCH](api/models/stats.md#timecopilot.models.stats.TARCH) | threshold ARCH (Zakoian), on the absolute value |
| [EGARCH](api/models/stats.md#timecopilot.models.stats.EGARCH) | exponential GARCH (Nelson) |
| [APARCH](api/models/stats.md#timecopilot.models.stats.APARCH) | asymmetric power ARCH |
| [FIGARCH](api/models/stats.md#timecopilot.models.stats.FIGARCH) | fractionally integrated GARCH (long memory) |
| [HARCH](api/models/stats.md#timecopilot.models.stats.HARCH) | heterogeneous ARCH over 1, 5 and 22 days |
| [AutoGARCH](api/models/stats.md#timecopilot.models.stats.AutoGARCH) | chooses once, by BIC, among 6 processes (GARCH, GJR, TARCH, EGARCH, APARCH, FIGARCH), orders up to 2 and 4 laws (normal, t, skewed t, GED), then re-estimates |
| [ARGARCH](api/models/stats.md#timecopilot.models.stats.ARGARCH) | AR mean with GARCH variance |
| [HARGARCH](api/models/stats.md#timecopilot.models.stats.HARGARCH) | HAR mean with GARCH variance |
| [GARCHInMean](api/models/stats.md#timecopilot.models.stats.GARCHInMean) | ARCH-in-mean: the variance enters the mean |
| [MIDASHyperbolic](api/models/stats.md#timecopilot.models.stats.MIDASHyperbolic) | MIDAS with hyperbolic lag weights |
| [RiskMetrics2006](api/models/stats.md#timecopilot.models.stats.RiskMetrics2006) | RiskMetrics 2006 (Zumbach): a mix of EWMAs with decays from 4 to 512 days; nothing estimated |
| [EWMA](api/models/stats.md#timecopilot.models.stats.EWMA) | exponentially weighted moving average (RiskMetrics 1994, lambda 0.94, nothing estimated); **baseline of the variance** |
| [ConstantVariance](api/models/stats.md#timecopilot.models.stats.ConstantVariance) | constant variance by maximum likelihood: the benchmark without dynamics |
| [StochVol](api/models/stats.md#timecopilot.models.stats.StochVol) | stochastic volatility, log sigma² an AR(1), by quasi-maximum likelihood with the Kalman filter on log r² (Harvey, Ruiz and Shephard, 1994) |

### log(r²) envelope

[`LogVarianceForecaster`][timecopilot.models.utils.forecaster.LogVarianceForecaster] turns a model of the level into a variance model: the level model forecasts log(r² + offset), and the forecast is mapped back to a variance with a smearing constant estimated on the 100 days before the forecast. No innovation law is estimated (the VaR uses the normal law) and the persistence is not available.

| Models | Package | Use |
|---|---|---|
| AutoARIMAVol, AutoETSVol, AutoCESVol, ThetaVol, DynamicOptimizedThetaVol | statsforecast | default, always compared |
| AutoLGBMVol, AutoXGBoostVol, AutoCatboostVol, AutoRandomForestVol, AutoLinearRegressionVol, AutoRidgeVol, AutoLassoVol, AutoElasticNetVol | mlforecast | default, optional: one hyperparameter search, then a re-estimation every 20 days |
| AutoNHITSVol, AutoNBEATSVol, AutoPatchTSTVol, AutoTFTVol, AutoDeepARVol | neuralforecast | default, optional; early stopping |
| ChronosVol, TimesFMVol, MoiraiVol, TiRexVol, TotoVol, SundialVol, FlowStateVol, PatchTSTFMVol, TimestralVol, TabbyVol, TafsutVol, T0Vol, KumoVol, SimonsVol, CIProtoVol, TimeH2OVol | foundationforecast | default where the running Python supports the package, optional |

TimeGPT and TabPFN have no variance version.

---

## What is not in the zoo, and why

Only standard models with a maintained Python implementation are included:

- **DCC, BEKK and other multivariate GARCH**, **Markov-switching GARCH**, **Realized GARCH**, **GAS models**: no maintained Python package (the references are R packages such as rmgarch and MSGARCH, and R is not used).
- **GARCH-X** (regressors in the variance equation): arch takes regressors in the mean only.
- **HAR-RV**: needs intraday realized variance, which daily returns do not provide.
