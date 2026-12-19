"""The forecast targets: what changes between "mean" and "variance".

Everything that depends on the target is read from TARGETS[target]. The agent,
the dataset parser and the CLI never test the target name themselves: adding a
target means adding one module (like mean.py or variance.py) and one entry here.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from ..models.stats import EWMA, SeasonalNaive
from . import mean, variance


@dataclass(frozen=True)
class TargetSpec:
    name: str
    metric: str
    """Name of the comparison metric, as shown to the user ("MASE")."""
    baseline: str
    """Alias of the reference model, always compared."""
    make_baseline: Callable
    """Builds the baseline when the user's models do not include it."""
    diagnose: Callable | None
    """Tests on the data before modelling (None: tsfeatures_tool only)."""
    check_input: Callable
    score: Callable
    compare: Callable
    forecast: Callable
    detect: Callable
    factual_text: Callable
    report: Callable
    """Markdown report of a finished analysis, attached to the result."""
    keywords: str
    """Regex of the words that name this target in a query ("" for none)."""
    history: Callable
    """The data before the evaluation days: diagnostics and features use only
    this part, so they see nothing of the days used to score the models."""
    instructions: str
    """Added to the LLM prompt ({models}: this target's models; "" for none)."""
    query_note: str
    """Added to the tables given to the question agent ("" for none)."""
    plot: Callable
    """plot(df, fcst_df, models, anomalies_df) -> matplotlib figure."""
    compare_required: bool
    """True: the comparison always takes every model of the target that is
    not `optional`, whatever the LLM names; the LLM only adds optional ones."""
    time_budget: float | None
    """Default seconds on top of the models always compared (None: no
    limit)."""
    estimate: Callable
    """estimate(df, h, freq, models, design) -> (table, notes, residuals): the
    estimation task (no forecast evaluation), see estimation.py."""
    complete_dates: bool
    """True: the dates missing inside a series are added, with missing
    values, before anything else (a model of the level needs regular dates).
    False for returns, whose calendar (trading days) is the data's own."""
    preprocessing: Callable
    """preprocessing(dataset, model) -> the report's Preprocessing section:
    what was done to the data before the selected model, and nothing else."""
    mislabelled: Callable
    """mislabelled(text, fcst_df) -> sentences that give a forecast number
    under the name of another quantity (the LLM guard drops them)."""


TARGETS: dict[str, TargetSpec] = {
    "mean": TargetSpec(
        name="mean",
        metric=mean.METRIC,
        baseline=mean.BASELINE,
        make_baseline=SeasonalNaive,
        diagnose=None,
        check_input=mean.check_input,
        score=mean.score,
        compare=mean.compare,
        forecast=mean.forecast,
        detect=mean.detect,
        factual_text=mean.factual_text,
        report=mean.report,
        keywords="",
        history=mean.history,
        instructions=mean.INSTRUCTIONS,
        query_note=mean.QUERY_NOTE,
        plot=mean.plot,
        compare_required=True,
        time_budget=mean.TIME_BUDGET,
        estimate=mean.estimate,
        complete_dates=True,
        preprocessing=mean.preprocessing,
        mislabelled=mean.mislabelled,
    ),
    "variance": TargetSpec(
        name="variance",
        metric=variance.METRIC,
        baseline=variance.BASELINE,
        make_baseline=EWMA,
        diagnose=variance.diagnose,
        check_input=variance.check_input,
        score=variance.score,
        compare=variance.compare,
        forecast=variance.forecast,
        detect=variance.detect,
        factual_text=variance.factual_text,
        report=variance.report,
        keywords=variance.KEYWORDS,
        history=variance.history,
        instructions=variance.INSTRUCTIONS,
        query_note=variance.QUERY_NOTE,
        plot=variance.plot_models,
        compare_required=True,
        time_budget=variance.TIME_BUDGET,
        estimate=variance.estimate,
        complete_dates=False,
        preprocessing=variance.preprocessing,
        mislabelled=variance.mislabelled,
    ),
}


def get_target(name: str) -> TargetSpec:
    """The TargetSpec of a target name; ValueError if unknown."""
    if name not in TARGETS:
        raise ValueError(f"target must be one of {list(TARGETS)}, not {name!r}")
    return TARGETS[name]


def target_from_text(text: str | None) -> str | None:
    """The target named in a free text, when exactly one target's keywords
    appear in it; None otherwise (the LLM's reading is then used)."""
    if not text:
        return None
    found = [
        name
        for name, spec in TARGETS.items()
        if spec.keywords and re.search(spec.keywords, text)
    ]
    return found[0] if len(found) == 1 else None
