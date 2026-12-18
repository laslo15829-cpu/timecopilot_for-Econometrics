"""Panel estimators: all the series of `df` stacked, each unique_id being a
unit and ds the date. They estimate, they do not forecast (`forecasts` is
False): they run in `TimeCopilot.estimate` only."""

from typing import Any, ClassVar

import numpy as np
import pandas as pd

from .utils.design import Design
from .utils.forecaster import INFERENCE_COLUMNS, Forecaster, Residuals

__all__ = ["DoubleMLPLR", "IV2SLS", "LinearDMLCATE", "OLSX", "PanelFE"]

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
    exogenous: bool = True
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
    exogenous: bool = True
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
        # IVResults (linearmodels types fit() as the OLS results it derives from)
        res: Any = model.fit(cov_type="clustered", clusters=clusters)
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
    exogenous: bool = True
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


DML_TREES = 100
"""Trees of the random forests of the nuisance functions (scikit-learn's
default)."""

DML_FOLDS = 5
"""Folds of the cross-fitting (DoubleML's default)."""

DML_SEED = 0
"""Seed of the forests and of the sample splitting, for reproducible
estimates."""


def _controls(df: pd.DataFrame, design: Design) -> list[str]:
    """The exogenous columns that are neither the treatment, an instrument,
    a moderator nor the cluster."""
    roles = {design.treatment, *design.instruments, *design.moderators, design.cluster}
    return [c for c in df.columns if c not in {"unique_id", "ds", "y", *roles}]


class DoubleMLPLR(Forecaster):
    """Average effect of `design.treatment` with possibly many controls, by
    double machine learning (DoubleML's partially linear regression,
    Chernozhukov et al., 2018): y and the treatment are each predicted from
    the controls by random forests with cross-fitting, and the effect is
    estimated on the residuals; standard errors clustered at
    `design.cluster`.

    Sensitivity to an omitted confounder (Chernozhukov, Cinelli, Newey,
    Sharma and Syrgkanis, 2022): the robustness value (share of residual
    variation a confounder must explain to remove the effect), and the
    bounds of the effect under a confounder as strong as the strongest
    observed control (DoubleML's benchmark). DML corrects for the observed
    confounders only: the sensitivity says how far the result holds."""

    supported_targets: ClassVar[frozenset[str]] = frozenset({"mean"})
    exogenous: bool = True
    forecasts: ClassVar[bool] = False
    needs_design: ClassVar[bool] = True
    assumption: ClassVar[str] = (
        "DoubleMLPLR assumes that every confounder of the treatment is among "
        "the controls. The sensitivity bounds only cover a confounder as "
        "strong as the observed control taken as benchmark: a stronger "
        "unobserved one can bias the effect beyond them (Chernozhukov et al., "
        "2022). With a confounder that is not observed, use an instrument "
        "(IV2SLS)."
    )

    def __init__(self, alias: str = "DoubleMLPLR"):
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
        """The effect, then the sensitivity as "statistic" rows. Key "dml"."""
        try:
            import doubleml as dml
        except ImportError as error:
            raise ValueError(
                f"{self.alias} needs doubleml (Python >= 3.12)."
            ) from error
        from sklearn.base import clone
        from sklearn.ensemble import RandomForestRegressor

        if design is None or design.treatment is None:
            raise ValueError(f"{self.alias} needs design=Design(treatment=...).")
        controls = _controls(df, design)
        if not controls:
            raise ValueError(f"{self.alias} needs control columns.")
        data = df.dropna(subset=["y", design.treatment, *controls]).reset_index(
            drop=True
        )
        data = data.assign(cluster_id=pd.factorize(data[design.cluster])[0])
        obj = dml.DoubleMLClusterData(
            data[["y", design.treatment, "cluster_id", *controls]],
            "y",
            design.treatment,
            cluster_cols="cluster_id",
            x_cols=controls,
        )
        learner = RandomForestRegressor(n_estimators=DML_TREES, random_state=DML_SEED)
        np.random.seed(DML_SEED)  # DoubleML draws its sample splits with numpy
        res = dml.DoubleMLPLR(obj, learner, clone(learner), n_folds=DML_FOLDS).fit()
        row = res.summary.iloc[0]
        key = "dml"
        rows = [
            (
                key,
                design.treatment,
                row["coef"],
                row["std err"],
                row["P>|t|"],
                "coefficient",
            )
        ]
        # robustness values (they do not depend on the scenario)
        res.sensitivity_analysis()
        stats = {
            "robustness_value": res.sensitivity_params["rv"][0],
            "robustness_value_at_level": res.sensitivity_params["rva"][0],
            "nobs": float(len(data)),
        }
        # bounds under a confounder as strong as the strongest observed control
        # whose benchmark is a valid scenario (DoubleML needs both strengths
        # below 1: a control that fully explains the treatment gives none)
        bench = pd.concat(
            [res.sensitivity_benchmark(benchmarking_set=[c]) for c in controls],
            keys=controls,
        )
        bench = bench[(bench["cf_y"] < 1) & (bench["cf_d"] < 1)]
        if not bench.empty:
            strongest = bench["delta_theta"].abs().idxmax()
            scenario = bench.loc[strongest]
            res.sensitivity_analysis(
                cf_y=float(scenario["cf_y"]),
                cf_d=float(scenario["cf_d"]),
                rho=float(scenario["rho"]),
            )
            theta = res.sensitivity_params["theta"]
            name = strongest[0]
            stats[f"effect_lower_if_confounder_like_{name}"] = theta["lower"][0]
            stats[f"effect_upper_if_confounder_like_{name}"] = theta["upper"][0]
        rows += [
            (key, k, float(v), np.nan, np.nan, "statistic") for k, v in stats.items()
        ]
        return pd.DataFrame(rows, columns=INFERENCE_COLUMNS)


class LinearDMLCATE(Forecaster):
    """Heterogeneous effect of `design.treatment` along `design.moderators`
    (EconML's LinearDML: double machine learning with an effect linear in the
    moderators, valid confidence intervals): the effect at the quartiles of
    each moderator, the others at their median."""

    supported_targets: ClassVar[frozenset[str]] = frozenset({"mean"})
    exogenous: bool = True
    forecasts: ClassVar[bool] = False
    needs_design: ClassVar[bool] = True
    assumption: ClassVar[str] = (
        "LinearDMLCATE assumes that every confounder of the treatment is among "
        "the controls; a confounder that is not observed shifts every "
        "conditional effect. With one, use an instrument (IV2SLS)."
    )

    def __init__(self, alias: str = "LinearDMLCATE"):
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
        """Rows of kind "cate", one per moderator and quartile. Key "cate"."""
        try:
            from econml.dml import LinearDML
        except ImportError as error:
            raise ValueError(f"{self.alias} needs econml (Python >= 3.12).") from error
        from sklearn.ensemble import RandomForestRegressor

        if design is None or design.treatment is None or not design.moderators:
            raise ValueError(
                f"{self.alias} needs design=Design(treatment=..., moderators=...)."
            )
        controls = _controls(df, design)
        mods = list(design.moderators)
        data = df.dropna(subset=["y", design.treatment, *mods, *controls])

        def forest():
            return RandomForestRegressor(n_estimators=DML_TREES, random_state=DML_SEED)

        est = LinearDML(
            model_y=forest(), model_t=forest(), cv=DML_FOLDS, random_state=DML_SEED
        ).fit(
            data["y"],
            data[design.treatment],
            X=data[mods],
            W=data[controls] if controls else None,
        )
        rows = []
        median = data[mods].median()
        for m in mods:
            for q in QUARTILES:
                point = median.copy()
                point[m] = data[m].quantile(q)
                inf = est.effect_inference(point.to_frame().T[mods])
                term = f"effect | {m}=q{q:.2f} ({point[m]:.3g})"
                rows.append(
                    (
                        "cate",
                        term,
                        float(inf.point_estimate[0]),
                        float(inf.stderr[0]),
                        float(inf.pvalue()[0]),
                        "cate",
                    )
                )
        return pd.DataFrame(rows, columns=INFERENCE_COLUMNS)
