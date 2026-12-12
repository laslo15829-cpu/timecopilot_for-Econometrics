"""The estimation task: each model estimated on all the data, without any
forecast evaluation, for the econometric reading of a target (coefficients,
standard errors, p-values, fit statistics, residual tests).

Shared by the targets: mean.estimate and variance.estimate choose the data
and the models, this module runs `Forecaster.estimate` on each model and
writes the table, the text and the figure. Every number of the text is read
from the table, which the models wrote.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from ..models.utils.design import Design
from ..models.utils.forecaster import INFERENCE_COLUMNS, Residuals
from .measures import RESIDUAL_NULLS, SIGNIFICANCE, residual_tests

MAX_PLOTTED_MODELS = 6
"""Panels of the estimation figure (one per model)."""


@dataclass
class EstimationResult:
    """What `TimeCopilot.estimate` returns."""

    target: str
    table: pd.DataFrame
    """One row per model, series and term (see INFERENCE_COLUMNS, plus
    "model")."""
    text: str
    """The table in words, written by the code."""
    notes: list[str] = field(default_factory=list)
    """Models left out, and why."""
    residuals: dict[tuple[str, str], Residuals] = field(default_factory=dict)
    """In-sample residuals per (model, series), for `plot_residuals`."""
    data: pd.DataFrame | None = None
    """The data estimated on (for the footer of `academic_table`)."""

    def plot(self, models: list[str] | None = None):
        """The estimates of each model (see `plot`)."""
        return plot(self.table, models)

    def academic_table(self, models: list[str] | None = None) -> pd.DataFrame:
        """The estimates side by side as in a paper (see `academic_table`)."""
        return academic_table(self.table, self.data, models)

    def plot_residuals(self, model: str, unique_id: str | None = None):
        """Residuals of one model over time, their autocorrelations and their
        quantiles against the normal law (see `plot_residuals`)."""
        return plot_residuals(self.residuals, model, unique_id)


def diagnostic_rows(uid: str, residuals: Residuals) -> pd.DataFrame:
    """The residual tests of one fit (measures.residual_tests) as rows of the
    estimation table, kind "diagnostic": the statistic in "estimate", its
    p-value in "pvalue". A multivariate fit gets the tests of each equation,
    named "equation: test"."""
    values = np.asarray(residuals.values, dtype=float)
    names = residuals.names or ("",) * values.shape[1]
    rows = []
    for j, name in enumerate(names):
        tests = residual_tests(
            values[:, j],
            residuals.regressors,
            standardized=residuals.standardized,
            ols=residuals.ols,
            n_params=residuals.n_params,
            ordered=residuals.ordered,
        )
        prefix = f"{name}: " if name else ""
        for test, (stat, p) in tests.items():
            rows.append((uid, prefix + test, stat, np.nan, p, "diagnostic"))
    return pd.DataFrame(rows, columns=INFERENCE_COLUMNS)


def estimate_models(
    df: pd.DataFrame, h: int, freq: str, models, design: Design | None = None
) -> tuple[pd.DataFrame, list[str], dict[tuple[str, str], Residuals]]:
    """`Forecaster.estimate` of each model on `df`. Returns the table of all
    the models (column "model" added; the residual tests of each fit as
    "diagnostic" rows), the notes on the models left out (no inference
    (None), not applicable (ValueError, e.g. a multivariate model on one
    series), or failed), and the residuals per (model, series)."""
    tables, none, notes, residuals = [], [], [], {}
    for model in models:
        try:
            table = model.estimate(df, h=h, freq=freq, design=design)
        except ValueError as error:
            notes.append(f"{model.alias} left out: {error}")
            continue
        except Exception as error:  # noqa: BLE001 - one model must not stop the others
            notes.append(f"{model.alias} failed: {type(error).__name__}: {error}")
            continue
        if table is None or table.empty:
            none.append(model.alias)
            continue
        for uid, res in model.residuals().items():
            residuals[(model.alias, uid)] = res
            table = pd.concat([table, diagnostic_rows(uid, res)], ignore_index=True)
        tables.append(table.assign(model=model.alias))
        if model.assumption:
            notes.append(model.assumption)
    if none:
        notes.append(
            "No inference: "
            + ", ".join(none)
            + " (no standard errors: pretrained, set or forecast-only models)."
        )
    if not tables:
        return pd.DataFrame(columns=["model", *INFERENCE_COLUMNS]), notes, residuals
    out = pd.concat(tables, ignore_index=True)
    out = out[["model", *[c for c in out.columns if c != "model"]]]
    return out, notes, residuals


def _interval(row, z: float) -> str:
    lo, hi = row.estimate - z * row.std_error, row.estimate + z * row.std_error
    return f"[{lo:.4g}, {hi:.4g}]"


def _diagnostic(row, level: float) -> str:
    """One residual test in words: statistic, p-value and what it rejects."""
    if not np.isfinite(row.pvalue):
        return f"{row.term}={row.estimate:.3g}"
    test = row.term.split(": ")[-1]
    verdict = "rejected" if row.pvalue < level else "not rejected"
    null = RESIDUAL_NULLS.get(test, "null")
    return f"{row.term} p={row.pvalue:.3f} ({null} {verdict})"


def text(table: pd.DataFrame, notes: list[str], level: float = SIGNIFICANCE) -> str:
    """The table in words: per model and series, each coefficient with its
    standard error, p-value and (1 - level) interval, the fit statistics,
    and the permutation importances ranked; then the notes."""
    z = stats.norm.ppf(1 - level / 2)
    pct = round(100 * (1 - level))
    lines = []
    for (model, uid), part in table.groupby(["model", "unique_id"], sort=False):
        lines.append(f"{model} on {uid}:")
        coef = part[part["kind"] == "coefficient"]
        for row in coef.itertuples():
            flag = "significant" if row.pvalue < level else "not significant"
            lines.append(
                f"  {row.term} = {row.estimate:.4g} (s.e. {row.std_error:.3g}, "
                f"p={row.pvalue:.3f}, {pct}% interval {_interval(row, z)}; "
                f"{flag} at {level:g})"
            )
        imp = part[part["kind"] == "importance"]
        imp = imp.sort_values("estimate", ascending=False)
        for row in imp.itertuples():
            lines.append(
                f"  {row.term}: permutation importance {row.estimate:.4g} "
                f"(s.d. {row.std_error:.3g})"
            )
        for row in part[part["kind"].isin(["marginal", "cate"])].itertuples():
            lines.append(
                f"  {row.term}: {row.estimate:.4g} (s.e. {row.std_error:.3g}, "
                f"p={row.pvalue:.3f})"
            )
        diag = part[part["kind"] == "diagnostic"]
        if not diag.empty:
            lines.append(
                "  tests: "
                + "; ".join(_diagnostic(r, level) for r in diag.itertuples())
            )
        stat = part[part["kind"] == "statistic"]
        if not stat.empty:
            lines.append(
                "  "
                + ", ".join(f"{r.term}={r.estimate:.4g}" for r in stat.itertuples())
            )
    return "\n".join([*lines, *notes])


def plot(table: pd.DataFrame, models: list[str] | None = None):
    """One panel per model (at most MAX_PLOTTED_MODELS): the coefficients
    with their 95% intervals (the error bars), or the permutation importances
    with their standard deviations. The series of a model share its panel."""
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(table["model"]))
    names = [m for m in names if models is None or m in models][:MAX_PLOTTED_MODELS]
    if not names:
        raise ValueError("Nothing to plot: no model gave estimates.")
    z = stats.norm.ppf(1 - SIGNIFICANCE / 2)
    parts = [
        table[
            (table["model"] == m)
            & table["kind"].isin(["coefficient", "importance", "marginal", "cate"])
        ]
        for m in names
    ]
    heights = [max(2.0, 0.35 * len(p)) for p in parts]
    fig, axes = plt.subplots(
        len(names),
        1,
        figsize=(9, sum(heights)),
        squeeze=False,
        gridspec_kw={"height_ratios": heights},
    )
    for ax, name, part in zip(axes[:, 0], names, parts, strict=True):
        labels = [
            f"{u}: {t}" if part["unique_id"].nunique() > 1 else t
            for u, t in zip(part["unique_id"], part["term"], strict=True)
        ]
        pos = np.arange(len(part))
        err = np.where(part["kind"] == "importance", 1.0, z) * part["std_error"]
        ax.errorbar(part["estimate"], pos, xerr=err.fillna(0), fmt="o", color="C0")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(pos, labels)
        ax.invert_yaxis()
        kind = "importance" if (part["kind"] == "importance").all() else "estimate"
        ax.set_title(f"{name} ({kind})")
    fig.tight_layout()
    return fig


STARS = ((0.01, "***"), (0.05, "**"), (0.10, "*"))
"""Significance stars of the academic table (the usual 1%, 5%, 10%)."""

FOOTER_TESTS = ("ljungbox", "arch_lm", "jarque_bera", "breusch_pagan", "cusum")
"""Residual tests shown in the footer of the academic table (p-values)."""


def _stars(p: float) -> str:
    return next((mark for level, mark in STARS if p < level), "")


def academic_table(
    table: pd.DataFrame, data: pd.DataFrame | None, models: list[str] | None = None
) -> pd.DataFrame:
    """One column per model and series, as in a paper: each coefficient with
    its stars over its standard error in parentheses; then the footer: number
    of observations, mean and standard deviation of the dependent variable,
    exogenous regressors (Yes/No), type of standard errors, fit statistics
    and the p-values of the main residual tests. Every cell is read from the
    estimation table or the data. Importances (no standard error) are left
    out: their models have no column."""
    part = table[table["kind"].isin(["coefficient", "statistic", "diagnostic"])]
    if models is not None:
        part = part[part["model"].isin(models)]
    keys = [
        k
        for k in dict.fromkeys(zip(part["model"], part["unique_id"], strict=True))
        if ((part["model"] == k[0]) & (part["kind"] == "coefficient")).any()
    ]
    cols, terms = {}, []
    exog = [
        c
        for c in (data.columns if data is not None else [])
        if c not in ("unique_id", "ds", "y")
    ]
    for model, uid in keys:
        rows = part[(part["model"] == model) & (part["unique_id"] == uid)]
        cell = {}
        for r in rows[rows["kind"] == "coefficient"].itertuples():
            terms.append(r.term)
            cell[r.term] = f"{r.estimate:.4g}{_stars(r.pvalue)} ({r.std_error:.3g})"
        stat = dict(zip(rows["term"], rows["estimate"], strict=True))
        diag = rows[rows["kind"] == "diagnostic"]
        pvals = dict(zip(diag["term"], diag["pvalue"], strict=True))
        for term in cell:
            if f"{term}: robust" in pvals:
                cell[term] += f" [{pvals[f'{term}: robust']:.3f}]"
        if "nobs" in stat:
            cell["Observations"] = f"{stat['nobs']:.0f}"
        if data is not None and str(uid) in set(map(str, data["unique_id"])):
            y = data.loc[data["unique_id"].astype(str) == str(uid), "y"]
            cell["Mean of y"] = f"{y.mean():.4g}"
            cell["S.d. of y"] = f"{y.std():.4g}"
        cell["Exogenous regressors"] = "Yes" if exog else "No"
        cell["Standard errors"] = "Model-based (likelihood or OLS)"
        if "n_units" in stat:  # panel estimators
            cell["Units"] = f"{stat['n_units']:.0f}"
            cell["Clusters"] = f"{stat['n_clusters']:.0f}"
            cell["Standard errors"] = "Clustered"
            for name in ("r2_within", "r2_between", "r2_overall"):
                cell[name] = f"{stat[name]:.4g}"
        for name in ("llf", "aic", "bic", "hqic"):
            if name in stat:
                cell[name.upper() if name != "llf" else "Log-likelihood"] = (
                    f"{stat[name]:.4g}"
                )
        for test in FOOTER_TESTS:
            if test in pvals:
                cell[f"{test} p"] = f"{pvals[test]:.3f}"
        cols[f"{model} ({uid})" if part["unique_id"].nunique() > 1 else model] = cell
    footer = [
        "Observations",
        "Units",
        "Clusters",
        "Mean of y",
        "S.d. of y",
        "Exogenous regressors",
        "Standard errors",
        "r2_within",
        "r2_between",
        "r2_overall",
        "Log-likelihood",
        "AIC",
        "BIC",
        "HQIC",
        *[f"{t} p" for t in FOOTER_TESTS],
    ]
    index = [*dict.fromkeys(terms), *footer]
    out = pd.DataFrame(cols).reindex(index).dropna(how="all").fillna("")
    out.attrs["note"] = (
        "*** p<0.01, ** p<0.05, * p<0.1; standard errors in parentheses; "
        "p-values with robust standard errors (QMLE sandwich, or Newey-West "
        "for least squares) in brackets, when the model gives them. "
        "Log-likelihood, AIC, BIC and HQIC compare models only on the same "
        "observations of the same dependent variable: not across models in "
        "levels and in differences, nor across samples of different lengths."
    )
    return out


def plot_residuals(
    residuals: dict[tuple[str, str], Residuals],
    model: str,
    unique_id: str | None = None,
):
    """For one model and series (the first one by default): the residuals
    over time, their autocorrelation function and their normal QQ plot
    (statsmodels graphics), one row per equation."""
    import matplotlib.pyplot as plt
    from statsmodels.graphics.gofplots import qqplot
    from statsmodels.graphics.tsaplots import plot_acf

    keys = [k for k in residuals if k[0] == model]
    if unique_id is not None:
        keys = [k for k in keys if k[1] == unique_id]
    if not keys:
        raise ValueError(f"No residuals for {model!r}: it gave no in-sample fit.")
    res = residuals[keys[0]]
    values = np.asarray(res.values, dtype=float)
    names = res.names or (keys[0][1],)
    kind = "standardized residuals" if res.standardized else "residuals"
    fig, axes = plt.subplots(len(names), 3, figsize=(13, 3 * len(names)), squeeze=False)
    for j, name in enumerate(names):
        e = values[:, j][np.isfinite(values[:, j])]
        axes[j, 0].plot(e, lw=0.8)
        axes[j, 0].axhline(0, color="k", lw=0.8)
        axes[j, 0].set_title(f"{model}, {name}: {kind}")
        plot_acf(e, ax=axes[j, 1], lags=min(40, len(e) // 5))
        qqplot(e, line="s", ax=axes[j, 2])
        axes[j, 2].set_title("Normal QQ plot")
    fig.tight_layout()
    return fig
