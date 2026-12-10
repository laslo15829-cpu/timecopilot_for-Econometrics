"""Layer rules of the project, checked on the source code.

models  <-  engine (forecaster.py)  <-  evaluation  <-  agent
A layer never imports a layer to its right, and only evaluation/targets.py
and evaluation/<target>.py may depend on the target name.
"""

import ast
import re
from pathlib import Path

import pytest

from timecopilot.evaluation import TARGETS
from timecopilot.models.utils.forecaster import VolatilityForecaster

ROOT = Path(__file__).parents[1] / "timecopilot"


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.add("." * node.level + node.module)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
    return out


@pytest.mark.parametrize("path", sorted((ROOT / "models").rglob("*.py")), ids=str)
def test_models_do_not_import_evaluation_nor_agent(path):
    assert not any("evaluation" in m or m.endswith("agent") for m in _imports(path)), (
        path
    )


@pytest.mark.parametrize("path", sorted((ROOT / "evaluation").glob("*.py")), ids=str)
def test_evaluation_does_not_import_the_agent(path):
    assert not any(m.endswith("agent") or "pydantic_ai" in m for m in _imports(path)), (
        path
    )


@pytest.mark.parametrize("path", sorted((ROOT / "evaluation").glob("*.py")), ids=str)
def test_evaluation_uses_only_the_public_model_contract(path):
    # no private attribute of a model, no duck typing on its attributes
    text = path.read_text()
    assert not re.search(r"model\._\w+", text), path
    assert "hasattr(model" not in text, path


def test_target_name_is_tested_only_in_the_evaluation_layer():
    pattern = re.compile(r"""target\s*[!=]=\s*["']""")
    for path in [ROOT / "agent.py", ROOT / "_cli.py", *(ROOT / "utils").glob("*.py")]:
        assert not pattern.search(path.read_text()), path


def test_every_target_has_a_baseline_with_that_target():
    for name, spec in TARGETS.items():
        assert name in spec.make_baseline().supported_targets


def test_variance_models_override_only_the_contract():
    from timecopilot.agent import DEFAULT_VARIANCE_MODELS

    for model in DEFAULT_VARIANCE_MODELS:
        assert isinstance(model, VolatilityForecaster)


def test_every_target_has_a_report_and_keywords():
    for spec in TARGETS.values():
        assert callable(spec.report) and isinstance(spec.keywords, str)


def test_agent_reads_target_text_from_the_table():
    # instructions, query notes and plots come from TargetSpec, not from
    # dictionaries keyed by target name in the agent
    text = (ROOT / "agent.py").read_text()
    for name in ["TARGET_INSTRUCTIONS", "QUERY_NOTES", "VARIANCE_INSTRUCTIONS"]:
        assert name not in text
    assert "variance_forecasters" not in text
    for spec in TARGETS.values():
        assert callable(spec.history) and callable(spec.plot)
        assert isinstance(spec.instructions, str)
        assert isinstance(spec.query_note, str)
