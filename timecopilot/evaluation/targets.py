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
