# Causal and panel estimators

Five estimators read `df` as a panel (each `unique_id` a unit, each `ds` a date) or as a cross-section, and estimate effects. They do not forecast (`forecasts=False`): they run in [`estimate`](estimation.md) only. The roles of the columns are given by a [`Design`][timecopilot.models.utils.design.Design].

!!! info "Compute time"
    PanelFE and OLSX: seconds (about 5 s together on 220 observations, with a wild cluster bootstrap of 9,999 draws). DoubleMLPLR and LinearDMLCATE fit random forests (100 trees, 5 folds): from seconds to minutes depending on the number of rows and controls.

## `Design`

```python
from timecopilot.models.utils.design import Design

design = Design(
    treatment="x",                 # the column whose effect is estimated (IV, DML)
    instruments=("z1", "z2"),      # excluded instruments of the treatment (IV)
    cluster="unique_id",           # level of the clustered standard errors
    fixed_effects=("unique_id", "ds"),  # unit and time fixed effects (panel models)
    interactions=(("x", "w"),),    # OLSX: adds x, w and x*w; slope of x at the quartiles of w
    moderators=("w",),             # LinearDMLCATE: columns along which the effect may vary
)
# then: est = tc.estimate(df, models=["IV2SLS", "DoubleMLPLR"], design=design)
```

The models tagged `needs_design` (IV2SLS, DoubleMLPLR, LinearDMLCATE) are left out with a note when no `design` is given or when it lacks the treatment or the instruments. Every column other than `unique_id`, `ds`, `y`, the treatment, the instruments, the moderators and the cluster is a control.

## PanelFE: two-way fixed effects

linearmodels `PanelOLS` (the Python counterpart of R's plm): `y` on the exogenous columns, with unit and time fixed effects.

- standard errors clustered at `design.cluster`;
- Driscoll-Kraay p-values, robust to dependence between the units (diagnostic rows);
- below 50 clusters, wild cluster bootstrap p-values (wildboottest, 9,999 draws, seed 0), on the same model with dummies in statsmodels;
- the poolability F test (null: no fixed effects needed), R² within, between and overall;
- a static model: no lag of `y`, because a lagged `y` with fixed effects is biased on short panels (Nickell, 1981) and Arellano-Bond GMM has no maintained Python package.

Example on the Grunfeld investment data (11 firms, 1935–1954), real output:

```python
import pandas as pd
from statsmodels.datasets import grunfeld
from timecopilot import TimeCopilot

g = grunfeld.load_pandas().data
df = pd.DataFrame(
    {
        "unique_id": g["firm"].astype(str),
        "ds": pd.to_datetime(g["year"].astype(int).astype(str)),
        "y": g["invest"],
        "value": g["value"],
        "capital": g["capital"],
    }
)
tc = TimeCopilot(llm="test")  # placeholder model: estimate never calls the LLM
est = tc.estimate(df, models=["PanelFE", "OLSX"])
print(est.text)
```

```text
PanelFE on panel:
  value = 0.1167 (s.e. 0.0113, p=0.000, 95% interval [0.09462, 0.1387]; significant at 0.05)
  capital = 0.3514 (s.e. 0.047, p=0.000, 95% interval [0.2594, 0.4435]; significant at 0.05)
  tests: value: driscoll_kraay p=0.000 (...); capital: driscoll_kraay p=0.000 (...);
  value: wild_bootstrap p=0.001 (...); capital: wild_bootstrap p=0.019 (...);
  poolability p=0.000 (no fixed effects (pooled OLS valid) rejected); jarque_bera p=0.000 (normality rejected);
  breusch_pagan p=0.000 (homoskedasticity rejected); white p=0.000 (homoskedasticity rejected)
  nobs=220, n_units=11, n_clusters=11, r2_within=0.7566, r2_between=0.7637, r2_overall=0.7625
OLSX on ols:
  Intercept = -38.41 (s.e. 18.1, p=0.034, 95% interval [-73.96, -2.864]; significant at 0.05)
  value = 0.1145 (s.e. 0.0162, p=0.000, 95% interval [0.08278, 0.1463]; significant at 0.05)
  capital = 0.2275 (s.e. 0.0855, p=0.008, 95% interval [0.05998, 0.395]; significant at 0.05)
  AME value: 0.1145 (s.e. 0.0162, p=0.000)
  ...
  nobs=220, r2=0.8179, r2_adj=0.8162
```

With 11 clusters, the wild bootstrap p-values are the reliable ones; the poolability test rejects pooled OLS, so the fixed effects are needed.

## IV2SLS: instrumental variables

linearmodels `IV2SLS`: the effect of `design.treatment` instrumented by `design.instruments`, the other columns as controls, unit fixed effects when the panel has several units, standard errors clustered at `design.cluster`. Diagnostics, each from the package that implements it:

| Diagnostic | Question | Package |
|---|---|---|
| first-stage F and partial R² | are the instruments weak? | linearmodels |
| Wu-Hausman | is the treatment endogenous? | linearmodels |
| Wooldridge's robust score, Sargan | over-identification (more instruments than treatments) | linearmodels |
| Anderson-Rubin | zero effect, valid with weak instruments | ivmodels |
| Cragg-Donald rank test | under-identification | ivmodels |

Not given, for want of a maintained Python package: Kleibergen-Paap's rk statistics, Montiel Olea-Pflueger's effective F, Lee et al.'s tF.

## OLSX: marginal effects

statsmodels OLS (formula) with the interactions of `design.interactions`, standard errors clustered at `design.cluster`, and the marginal effects of marginaleffects (the Python port of the R package): the average marginal effect (AME) of each regressor, the marginal effect at the means (MEM), and for each interaction (x, w) the slope of x at the quartiles of w. statsmodels' `get_margeff` is not used: it treats x·w as a third variable and gives a wrong effect of x when the model has interactions. Needs Python 3.12 or later.

## DoubleMLPLR: double machine learning

DoubleML's partially linear regression (Chernozhukov et al., 2018): `y` and the treatment are each predicted from the controls by random forests with 5-fold cross-fitting, and the effect is estimated on the residuals, with standard errors clustered at `design.cluster`.

Sensitivity to an omitted confounder (Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis, 2022), as statistic rows: the **robustness value** (the share of residual variation a confounder must explain to remove the effect) and the **bounds** of the effect under a confounder as strong as the strongest observed control (DoubleML's benchmark). The notes state the assumption: every confounder is among the controls; the sensitivity says how far the result holds if not. Needs Python 3.12 or later.

## LinearDMLCATE: heterogeneous effects

EconML's `LinearDML`: double machine learning with an effect linear in `design.moderators`, with valid confidence intervals. Rows of kind `cate`: the effect at the quartiles of each moderator, the others at their median. Same assumption as DoubleMLPLR. Needs Python 3.12 or later.

## Not included

- **DoWhy** refuters (placebo, random common cause): the sensitivity analysis of DoubleML covers the omitted-confounder question; DoWhy's placebo refuter fails on its current release.
- **PySensemakr**, **konfound**, Oster's delta: PySensemakr's benchmark bounds fail with pandas 2; the others have no maintained Python package.
- **Panel tests** of Wooldridge (serial correlation), Pesaran's CD (cross-sectional dependence): no maintained Python package.
