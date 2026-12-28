"""The inputs of the web Space (web/space): the CSV reader and the line of
Python, neither of which may invent data or execute anything."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "web" / "space"))

import sources  # noqa: E402
from code_line import parse_line  # noqa: E402

from timecopilot import EvalConfig  # noqa: E402


def test_line_is_read():
    method, given, kwargs = parse_line(
        'result = tc.analyze(df, h=12, freq="MS", config=EvalConfig(n_windows=3))'
    )
    assert (method, given) == ("analyze", None)
    assert kwargs == {"h": 12, "freq": "MS", "config": EvalConfig(n_windows=3)}
    assert parse_line('tc.estimate("^FCHI", models=["GARCH"])') == (
        "estimate",
        "^FCHI",
        {"models": ["GARCH"]},
    )


@pytest.mark.parametrize(
    "line",
    [
        "__import__('os').system('id')",
        "tc.analyze(df, h=__import__('os').getpid())",
        "tc.analyze(df, query=open('/etc/passwd').read())",
        "tc.analyze(open('/etc/passwd'))",
        "tc.analyze(df, **{'h': 1})",
        "tc.analyze(df); import os",
        "tc.llm.analyze(df)",
        "tc.__init__(df)",
        "tc.analyze(df, X_df=1)",
        "tc.analyze(df, config=EvalConfig(n_windows=exec('1')))",
        "tc.analyze(df, h=(lambda: 1)())",
        "tc.query('x')",
        "tc.analyze()",
        "",
        "tc.analyze(df,",
    ],
)
def test_other_code_is_refused(line):
    with pytest.raises(ValueError):
        parse_line(line)


def test_french_csv():
    text = "Date;Rendement\n03/01/2024;1,5\n04/01/2024;-2,25\n25/01/2024;3\n"
    df, note = sources.read_csv(text)
    assert df["y"].tolist() == [1.5, -2.25, 3.0]
    assert df["ds"].dt.strftime("%Y-%m-%d").tolist() == [
        "2024-01-03",
        "2024-01-04",
        "2024-01-25",
    ]
    assert "Rendement" in note


def test_columns_are_asked_for_when_unclear():
    text = "date,a,b\n2024-01-01,1,2\n2024-01-02,3,4\n"
    with pytest.raises(ValueError, match="Which column holds the values"):
        sources.read_csv(text)
    df, _ = sources.read_csv(text, {"y": "a", "exog": ["b"]})
    assert list(df.columns) == ["unique_id", "ds", "y", "b"]


def test_year_column():
    df, _ = sources.read_csv("year,y\n2001,1\n2002,2\n2003,3\n")
    assert df["ds"].dt.year.tolist() == [2001, 2002, 2003]


def test_text_in_the_values_is_an_error():
    with pytest.raises(ValueError, match="not numbers"):
        sources.read_csv("ds,y\n2024-01-01,1\n2024-01-02,abc\n")


def test_pasted_values():
    rows = "\n".join(f"2024-0{m}-01, {m}.5" for m in range(1, 7))
    table, question = sources.pasted_in(f"Forecast 3 months:\n{rows}")
    df, _ = sources.read_csv(table)
    assert question == "Forecast 3 months:"
    assert df["y"].tolist() == [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
    assert sources.pasted_in("What about 2024-01-01, 5?") is None


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/a.csv",
        "https://127.0.0.1/a.csv",
        "https://169.254.169.254/latest",
        "https://localhost/a.csv",
        "https:///a.csv",
    ],
)
def test_links_to_private_addresses_are_refused(url):
    with pytest.raises(ValueError):
        sources.read_link(url)
