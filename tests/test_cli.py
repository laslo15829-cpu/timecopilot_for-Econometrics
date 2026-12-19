"""The `timecopilot forecast` command, run with a scripted LLM on CSV files."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import test_mean_target_regression as mean  # noqa: E402
import test_variance_target as variance  # noqa: E402
from pydantic_ai.models.function import FunctionModel  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

import timecopilot._cli as cli  # noqa: E402
from timecopilot.agent import TimeCopilot  # noqa: E402


def _invoke(monkeypatch, agent, args):
    monkeypatch.setattr(cli, "TimeCopilotAgent", lambda llm, retries: agent)
    return CliRunner().invoke(cli.app, args)


def test_csv_with_integer_ids_mean(monkeypatch, tmp_path):
    """Ids 0, 1 in a CSV are read as integers: they must not be scored as a
    model (the validator then asked for the model "unique_id")."""
    path = tmp_path / "series.csv"
    df = mean._series()
    df.assign(unique_id=df["unique_id"].astype(int)).to_csv(path, index=False)
    script = mean.ScriptedLLM([mean.FINAL_OUTPUT])
    agent = TimeCopilot(
        llm=FunctionModel(script.__call__),
        forecasters=[mean.SeasonalNaive(), mean.HistoricAverage()],
    )
    args = ["forecast", str(path), "-h", str(mean.H), "-f", mean.FREQ]
    result = _invoke(monkeypatch, agent, [*args, "-s", str(mean.SEASONALITY)])
    assert result.exit_code == 0, result.output
    assert "unique_id" not in agent.eval_df.columns
    assert mean.SELECTED_MODEL in result.output


def test_csv_with_integer_ids_variance(monkeypatch, tmp_path):
    path = tmp_path / "returns.csv"
    df = variance._returns()
    ids = {u: i for i, u in enumerate(df["unique_id"].unique())}
    df.assign(unique_id=df["unique_id"].map(ids)).to_csv(path, index=False)
    llm, _ = variance._scripted_llm()
    agent = TimeCopilot(llm=FunctionModel(llm), forecasters=variance._small_zoo())
    args = ["forecast", str(path), "-h", "5", "-f", "D", "--target", "variance"]
    result = _invoke(monkeypatch, agent, args)
    assert result.exit_code == 0, result.output
    assert "unique_id" not in agent.eval_df.columns
    assert "VaR 99% backtest" in result.output
