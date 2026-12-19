"""analyze draws the forecast by itself (plot=True), the code not the LLM."""

import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt  # noqa: E402
import test_mean_target_regression as mean  # noqa: E402
import test_variance_target as variance  # noqa: E402
from pydantic_ai.models.function import FunctionModel  # noqa: E402

from timecopilot import TimeCopilot  # noqa: E402


def test_mean_analysis_draws_its_figure():
    _, _, _, result = mean._run()
    assert isinstance(result.figure, plt.Figure)


def test_variance_analysis_draws_its_figure():
    llm, _ = variance._scripted_llm()
    tc = TimeCopilot(llm=FunctionModel(llm), forecasters=variance._small_zoo())
    result = tc.analyze(df=variance._returns(), h=5, freq="D", target="variance")
    assert isinstance(result.figure, plt.Figure)


def test_no_figure_with_plot_false():
    before = plt.get_fignums()
    llm, _ = variance._scripted_llm()
    tc = TimeCopilot(llm=FunctionModel(llm), forecasters=variance._small_zoo())
    result = tc.analyze(
        df=variance._returns(), h=5, freq="D", target="variance", plot=False
    )
    assert result.figure is None
    assert plt.get_fignums() == before


def test_figure_is_shown_once_in_a_notebook(monkeypatch):
    IPython = pytest.importorskip(
        "IPython", reason="IPython is not a dependency (absent on Python 3.10)"
    )
    import IPython.display

    from timecopilot.agent import _show_in_notebook

    shown: list = []
    monkeypatch.setattr(IPython, "get_ipython", lambda: type("K", (), {"kernel": 1}))
    monkeypatch.setattr(IPython.display, "display", shown.append)
    fig = plt.figure()
    assert _show_in_notebook(fig) is fig
    assert shown == [fig]
    assert fig.number not in plt.get_fignums()  # not drawn again at cell end
