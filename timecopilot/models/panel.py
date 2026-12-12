"""Panel estimators: all the series of `df` stacked, each unique_id being a
unit and ds the date. They estimate, they do not forecast (`forecasts` is
False): they run in `TimeCopilot.estimate` only."""

from typing import ClassVar

import numpy as np
import pandas as pd

from .utils.design import Design
from .utils.forecaster import INFERENCE_COLUMNS, Forecaster, Residuals

__all__ = ["PanelFE"]

WILD_BOOTSTRAP_CLUSTERS = 50
"""Below this number of clusters, the clustered standard errors are too
small (Cameron, Gelbach and Miller, 2008): the p-value of each coefficient
is also given by the wild cluster bootstrap."""

WILD_BOOTSTRAP_DRAWS = 9999
"""Draws of the wild cluster bootstrap."""

WILD_BOOTSTRAP_SEED = 0
"""Seed of the wild cluster bootstrap, so that its p-values are reproducible."""


class PanelFE(Forecaster):
    """Linear panel model with unit and time fixed effects (linearmodels
    PanelOLS, the Python counterpart of R's plm): y on the exogenous columns
    of `df`, within each unit and date. Standard errors clustered at
    `design.cluster` (unique_id by default), and also Driscoll-Kraay's,
    robust to dependence between the units. Below WILD_BOOTSTRAP_CLUSTERS
    clusters, wild cluster bootstrap p-values (wildboottest, on the same
    model with dummies in statsmodels).

    Static model: no lag of y. With fixed effects and a short time dimension,
    a lagged y is biased (Nickell, 1981), and the standard remedy
    (Arellano-Bond GMM) has no maintained Python package."""

    supported_targets: ClassVar[frozenset[str]] = frozenset({"mean"})
    exogenous: ClassVar[bool] = True
    panel: ClassVar[bool] = True
    forecasts: ClassVar[bool] = False

    def __init__(self, alias: str = "PanelFE"):
        self.alias = alias

    def forecast(self, df, h, freq=None, level=None, quantiles=None, **kwargs):
        raise ValueError(f"{self.alias} estimates a panel and does not forecast.")

    def estimate(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        design: Design | None = None,
    ) -> pd.DataFrame:
        """Coefficients of the exogenous columns with clustered standard
        errors; Driscoll-Kraay and (few clusters) wild bootstrap p-values as
        "diagnostic" rows; fit statistics (R² within, between and overall,
        poolability F test, units and clusters). One key, "panel"."""
        from linearmodels.panel import PanelOLS

        design = design or Design()
        cols = [c for c in df.columns if c not in ("unique_id", "ds", "y")]
        if not cols:
            raise ValueError(f"{self.alias} needs exogenous columns.")
        if df["unique_id"].nunique() < 2:
            raise ValueError(f"{self.alias} needs at least two units.")
        data = df.dropna(subset=["y", *cols]).set_index(["unique_id", "ds"])
        effects = {
            "entity_effects": "unique_id" in design.fixed_effects,
            "time_effects": "ds" in design.fixed_effects,
        }
        model = PanelOLS(data["y"], data[cols], **effects)
        clusters = pd.Series(
            pd.factorize(data.reset_index()[design.cluster])[0], index=data.index
        )
        res = model.fit(cov_type="clustered", clusters=clusters)
        dk = model.fit(cov_type="kernel")
        n_clusters = int(clusters.nunique())
        key = "panel"
        rows = [
            (key, c, res.params[c], res.std_errors[c], res.pvalues[c], "coefficient")
            for c in cols
        ]
        rows += [
            (
                key,
                f"{c}: driscoll_kraay",
                res.params[c],
                np.nan,
                dk.pvalues[c],
                "diagnostic",
            )
            for c in cols
        ]
        if n_clusters < WILD_BOOTSTRAP_CLUSTERS:
            rows += [
                (key, f"{c}: wild_bootstrap", res.params[c], np.nan, p, "diagnostic")
                for c, p in self._wild_bootstrap(data, cols, clusters, effects).items()
            ]
        stats = {
            "nobs": res.nobs,
            "n_units": res.entity_info.total,
            "n_clusters": n_clusters,
            "r2_within": res.rsquared_within,
            "r2_between": res.rsquared_between,
            "r2_overall": res.rsquared_overall,
        }
        rows += [
            (key, k, float(v), np.nan, np.nan, "statistic") for k, v in stats.items()
        ]
        rows.append(
            (
                key,
                "poolability",
                res.f_pooled.stat,
                np.nan,
                res.f_pooled.pval,
                "diagnostic",
            )
        )
        X = data[cols].to_numpy(dtype=float)
        self.residuals_ = {
            key: Residuals(
                values=np.asarray(res.resids, dtype=float)[:, None],
                regressors=np.column_stack([np.ones(len(X)), X]),
                ordered=False,
            )
        }
        return pd.DataFrame(rows, columns=INFERENCE_COLUMNS)

    @staticmethod
    def _wild_bootstrap(data, cols, clusters, effects) -> dict[str, float]:
        """Wild cluster bootstrap p-value of each coefficient (wildboottest,
        on the same regression with unit and date dummies in statsmodels)."""
        import statsmodels.formula.api as smf
        from wildboottest.wildboottest import wildboottest

        flat = data.reset_index()
        flat.columns = [str(c) for c in flat.columns]
        names = {c: f"x{j}" for j, c in enumerate(cols)}
        flat = flat.rename(columns=names)
        formula = "y ~ " + " + ".join(names.values())
        if effects["entity_effects"]:
            formula += " + C(unique_id)"
        if effects["time_effects"]:
            formula += " + C(ds)"
        model = smf.ols(formula, data=flat)
        out = {}
        for c, name in names.items():
            res = wildboottest(
                model,
                param=name,
                cluster=clusters.to_numpy(),
                B=WILD_BOOTSTRAP_DRAWS,
                seed=WILD_BOOTSTRAP_SEED,
                show=False,
            )
            out[c] = float(res["p-value"].iloc[0])
        return out
