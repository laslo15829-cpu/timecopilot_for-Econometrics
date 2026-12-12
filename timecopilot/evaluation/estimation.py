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

from ..models.utils.forecaster import INFERENCE_COLUMNS
from .measures import SIGNIFICANCE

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

    def plot(self, models: list[str] | None = None):
        """The estimates of each model (see `plot`)."""
        return plot(self.table, models)


def estimate_models(
    df: pd.DataFrame, h: int, freq: str, models
) -> tuple[pd.DataFrame, list[str]]:
    """`Forecaster.estimate` of each model on `df`. Returns the table of all
    the models (column "model" added) and the notes on the models left out:
    no inference (None), not applicable (ValueError, e.g. a multivariate
    model on one series), or failed."""
    tables, none, notes = [], [], []
    for model in models:
        try:
            table = model.estimate(df, h=h, freq=freq)
        except ValueError as error:
            notes.append(f"{model.alias} left out: {error}")
            continue
        except Exception as error:  # noqa: BLE001 - one model must not stop the others
            notes.append(f"{model.alias} failed: {type(error).__name__}: {error}")
            continue
        if table is None or table.empty:
            none.append(model.alias)
            continue
        tables.append(table.assign(model=model.alias))
    if none:
        notes.append(
            "No inference: "
            + ", ".join(none)
            + " (no standard errors: pretrained, set or forecast-only models)."
        )
    if not tables:
        return pd.DataFrame(columns=["model", *INFERENCE_COLUMNS]), notes
    out = pd.concat(tables, ignore_index=True)
    return out[["model", *[c for c in out.columns if c != "model"]]], notes


def _interval(row, z: float) -> str:
    lo, hi = row.estimate - z * row.std_error, row.estimate + z * row.std_error
    return f"[{lo:.4g}, {hi:.4g}]"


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
        table[(table["model"] == m) & (table["kind"] != "statistic")] for m in names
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
