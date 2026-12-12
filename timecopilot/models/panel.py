"""Panel estimators: all the series of `df` stacked, each unique_id being a
unit and ds the date. They estimate, they do not forecast (`forecasts` is
False): they run in `TimeCopilot.estimate` only."""

from typing import ClassVar

import numpy as np
import pandas as pd

from .utils.design import Design
from .utils.forecaster import INFERENCE_COLUMNS, Forecaster, Residuals

__all__ = ["IV2SLS", "OLSX", "PanelFE"]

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


class IV2SLS(Forecaster):
    """Instrumental variables by two-stage least squares (linearmodels): the
    effect of `design.treatment` instrumented by `design.instruments`, the
    other exogenous columns as controls, unit fixed effects when the panel
    has several units, standard errors clustered at `design.cluster`.

    Diagnostics, each from the package that implements it: first-stage F and
    partial R² (weak instruments), Wu-Hausman (endogeneity), Wooldridge's
    robust score test and Sargan's (overidentification, more instruments
    than treatments), the Anderson-Rubin test of a zero effect (valid with
    weak instruments) and the Cragg-Donald rank test (ivmodels). Not given,
    for want of a maintained Python package: Kleibergen-Paap's rk statistics,
    Montiel Olea-Pflueger's effective F outside pyfixest, Lee et al.'s tF."""

    supported_targets: ClassVar[frozenset[str]] = frozenset({"mean"})
    exogenous: ClassVar[bool] = True
    forecasts: ClassVar[bool] = False
    needs_design: ClassVar[bool] = True

    def __init__(self, alias: str = "IV2SLS"):
        self.alias = alias

    def forecast(self, df, h, freq=None, level=None, quantiles=None, **kwargs):
        raise ValueError(f"{self.alias} estimates an effect and does not forecast.")

    def estimate(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        design: Design | None = None,
    ) -> pd.DataFrame:
        """The effect of the treatment and the controls, with the IV
        diagnostics as "statistic" and "diagnostic" rows. One key, "iv"."""
        from linearmodels.iv import IV2SLS as LinearModelsIV2SLS

        if design is None or design.treatment is None or not design.instruments:
            raise ValueError(
                f"{self.alias} needs design=Design(treatment=..., instruments=...)."
            )
        roles = {design.treatment, *design.instruments, design.cluster}
        controls = [c for c in df.columns if c not in {"unique_id", "ds", "y", *roles}]
        data = df.dropna(subset=["y", design.treatment, *design.instruments, *controls])
        data = data.reset_index(drop=True)
        exog = pd.DataFrame({"const": 1.0}, index=data.index)
        if controls:
            exog = exog.join(data[controls])
        if data["unique_id"].nunique() > 1:
            exog = exog.join(
                pd.get_dummies(
                    data["unique_id"], prefix="fe", drop_first=True, dtype=float
                )
            )
        clusters = pd.Series(pd.factorize(data[design.cluster])[0], index=data.index)
        model = LinearModelsIV2SLS(
            data["y"], exog, data[[design.treatment]], data[list(design.instruments)]
        )
        res = model.fit(cov_type="clustered", clusters=clusters)
        key = "iv"
        shown = [design.treatment, "const", *controls]
        rows = [
            (key, t, res.params[t], res.std_errors[t], res.pvalues[t], "coefficient")
            for t in shown
        ]
        first = res.first_stage.diagnostics.loc[design.treatment]
        rows += [
            (
                key,
                "first_stage_f",
                first["f.stat"],
                np.nan,
                first["f.pval"],
                "diagnostic",
            ),
            (key, "partial_r2", first["partial.rsquared"], np.nan, np.nan, "statistic"),
        ]
        tests = {"wu_hausman": res.wu_hausman()}
        if len(design.instruments) > 1:
            tests["wooldridge_overid"] = res.wooldridge_overid
            tests["sargan"] = res.sargan
        rows += [
            (key, name, t.stat, np.nan, t.pval, "diagnostic")
            for name, t in tests.items()
        ]
        rows += self._weak_iv_tests(data, design, exog, key)
        rows += [
            (key, "nobs", float(res.nobs), np.nan, np.nan, "statistic"),
            (key, "n_clusters", float(clusters.nunique()), np.nan, np.nan, "statistic"),
        ]
        return pd.DataFrame(rows, columns=INFERENCE_COLUMNS)

    @staticmethod
    def _weak_iv_tests(data, design, exog, key) -> list[tuple]:
        """Anderson-Rubin test of a zero effect and Cragg-Donald rank test
        (ivmodels), the controls and fixed effects partialled out."""
        from ivmodels.tests import anderson_rubin_test, rank_test

        Z = data[list(design.instruments)].to_numpy(dtype=float)
        X = data[[design.treatment]].to_numpy(dtype=float)
        y = data["y"].to_numpy(dtype=float)
        C = exog.drop(columns="const").to_numpy(dtype=float)
        C = C if C.shape[1] else None
        ar, ar_p = anderson_rubin_test(Z, X, y, beta=np.zeros(1), C=C)
        rk, rk_p = rank_test(Z, X, C=C)
        return [
            (key, "anderson_rubin", float(ar), np.nan, float(ar_p), "diagnostic"),
            (key, "rank_cragg_donald", float(rk), np.nan, float(rk_p), "diagnostic"),
        ]


QUARTILES = (0.25, 0.5, 0.75)
"""Values of the conditioning variable at which the conditional slopes are
given: its quartiles, computed on the data."""


class OLSX(Forecaster):
    """Linear regression with interactions (statsmodels formula), standard
    errors clustered at `design.cluster`, and its marginal effects computed by
    marginaleffects (the Python port of the R package): the average marginal
    effect (AME) of each regressor, the marginal effect at the means (MEM),
    and for each interaction (x, w) the slope of x at the quartiles of w.
    Without interaction the marginal effect is the coefficient.

    marginaleffects rather than statsmodels' get_margeff: get_margeff takes
    the product x:w as a third variable and gives a wrong effect of x when
    the model has interactions. marginaleffects needs Python >= 3.12."""

    supported_targets: ClassVar[frozenset[str]] = frozenset({"mean"})
    exogenous: ClassVar[bool] = True
    forecasts: ClassVar[bool] = False

    def __init__(self, alias: str = "OLSX"):
        self.alias = alias

    def forecast(self, df, h, freq=None, level=None, quantiles=None, **kwargs):
        raise ValueError(f"{self.alias} estimates effects and does not forecast.")

    def estimate(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        design: Design | None = None,
    ) -> pd.DataFrame:
        """Coefficients, fit statistics and the marginal effects as rows of
        kind "marginal". One key, "ols"."""
        import statsmodels.formula.api as smf

        try:
            from marginaleffects import avg_slopes, datagrid, slopes
        except ImportError as error:
            raise ValueError(
                f"{self.alias} needs marginaleffects (Python >= 3.12)."
            ) from error
        design = design or Design()
        cols = [
            c for c in df.columns if c not in ("unique_id", "ds", "y", design.cluster)
        ]
        if not cols:
            raise ValueError(f"{self.alias} needs exogenous columns.")
        data = df.dropna(subset=["y", *cols]).reset_index(drop=True)
        names = {c: f"x{j}" for j, c in enumerate(cols)}
        back = {v: k for k, v in names.items()}
        flat = data[["y", *cols]].rename(columns=names)
        terms = list(names.values())
        terms += [f"{names[a]}:{names[b]}" for a, b in design.interactions]
        groups = pd.factorize(data[design.cluster])[0]
        res = smf.ols("y ~ " + " + ".join(terms), data=flat).fit(
            cov_type="cluster", cov_kwds={"groups": groups}
        )

        def label(term: str) -> str:
            return ":".join(back.get(t, t) for t in term.split(":"))

        key = "ols"
        rows = [
            (key, label(t), res.params[t], res.bse[t], res.pvalues[t], "coefficient")
            for t in res.params.index
        ]
        stats = {"nobs": res.nobs, "r2": res.rsquared, "r2_adj": res.rsquared_adj}
        rows += [
            (key, k, float(v), np.nan, np.nan, "statistic") for k, v in stats.items()
        ]
        for c, name in names.items():
            for what, out in (
                ("AME", avg_slopes(res, variables=name)),
                ("MEM", slopes(res, variables=name, newdata="mean")),
            ):
                rows.append(_marginal(key, f"{what} {c}", out.to_dicts()[0]))
        for a, b in design.interactions:
            grid = [float(q) for q in data[b].quantile(QUARTILES)]
            out = slopes(
                res,
                variables=names[a],
                newdata=datagrid(res, **{names[b]: grid}),
            )
            for q, row in zip(QUARTILES, out.to_dicts(), strict=True):
                term = f"slope {a} | {b}=q{q:.2f} ({row[names[b]]:.3g})"
                rows.append(_marginal(key, term, row))
        return pd.DataFrame(rows, columns=INFERENCE_COLUMNS)


def _marginal(key: str, term: str, row: dict) -> tuple:
    """One marginaleffects result as a row of kind "marginal"."""
    return (
        key,
        term,
        float(row["estimate"]),
        float(row["std_error"]),
        float(row["p_value"]),
        "marginal",
    )
