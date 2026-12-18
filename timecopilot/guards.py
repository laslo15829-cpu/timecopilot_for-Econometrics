"""Checks of the texts written by the LLM, against the tool results.

The report of an analysis is written by the code from the tables (see the
target's `factual_text`). The LLM still writes a few free texts
(`model_details`, `forecast_analysis`, the answer to the user's question).
These checks keep them to what the tools returned:

- **Numbers.** A number of the text must be found in the tool results, at
  the precision written. A number with decimals (a score, a p-value, a
  parameter) must also be *bound* to what produced it: it must appear in a
  piece of a tool result that shares a name with the sentence (a model, a
  test, a parameter, a column). A "0.05" found anywhere is not enough. Whole
  numbers (counts, horizons, levels, dates) only need to be found. Numbers
  written in words ("two", "half") are read as numbers and checked the same
  way.
- **Verdicts.** The words that state a test result (significant, stationary,
  outperforms...) are refused in the LLM's texts about the analysis: the
  code states every test result by rule from its p-value (see
  `evaluation.measures.verdict`), in the same factual form everywhere.

What fails is sent back to the LLM once (a retry); on the last try the
sentences at fault are removed.
"""

import re

from pydantic_ai.messages import SystemPromptPart, ToolReturnPart, UserPromptPart

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

NUMBER_WORDS: dict[str, str] = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
    "thousand": "1000",
    "half": "0.5",
    "quarter": "0.25",
    "twice": "2",
    "double": "2",
    "triple": "3",
    "dozen": "12",
}
"""Numbers in words, and the number each one stands for. "one" is left out:
it is mostly a pronoun ("one of the models")."""

_TOKEN = re.compile(
    NUMBER.pattern
    + r"|\b(?:"
    + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)

STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "than",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "with",
        "not",
        "no",
        "lower",
        "higher",
        "better",
        "worse",
        "model",
        "models",
        "forecast",
        "forecasts",
        "series",
        "day",
        "days",
        "value",
        "values",
        "test",
        "tests",
        "last",
        "first",
        "per",
        "over",
        "under",
        "after",
        "before",
        "each",
        "every",
        "all",
    ]
)
"""Words too common to bind a number to what produced it."""

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")

VERDICT_WORDS = re.compile(
    r"\b(?:(?:in|non-?)?significant(?:ly)?|significance|(?:non-?)?stationary|"
    r"stationarity|outperform(?:s|ed|ing)?|clearly|substantially|strongly|"
    r"reject(?:s|ed|ing)?|confirm(?:s|ed)?|proves?|evidence)\b",
    re.IGNORECASE,
)
"""Words that state a test result. The code writes these results by rule
(evaluation.measures.verdict); in the LLM's texts they are refused."""

_SENTENCE = re.compile(r"(?<=\.)[ \t]+")


def _labels(text: str) -> set[str]:
    """The names in a text that can bind a number: words, lower case,
    without the common ones."""
    return {w.lower() for w in _WORD.findall(text)} - STOP_WORDS - set(NUMBER_WORDS)


def _segments(sources: str) -> list[tuple[str, set[str]]]:
    """The tool results cut into pieces (lines, then items separated by ", "
    or "; "), each with its labels: a number is bound to the piece it is in."""
    out = []
    for line in sources.split("\n"):
        for piece in re.split(r"[;,]\s+", line):
            if NUMBER.search(piece):
                out.append((piece, _labels(piece)))
    return out


def _matches(token: str, values: list[float]) -> bool:
    """Whether a number, at the precision written, is one of `values`."""
    value = float(token)
    digits = len(token.split(".")[1]) if "." in token else 0
    return any(abs(round(k, digits) - value) < 0.5 * 10**-digits for k in values)


def _numbers(text: str) -> list[tuple[str, str]]:
    """(as written, as a number) for each number of a text, in digits or words."""
    out = []
    for match in _TOKEN.finditer(text):
        written = match.group(0)
        out.append((written, NUMBER_WORDS.get(written.lower(), written)))
    return out


def unsupported_numbers(text: str, sources: str) -> list[str]:
    """Numbers of `text` that the tool results do not back, as written.

    A whole number is backed when it is found in `sources`. A number with
    decimals is backed when it is found in a piece of `sources` (see
    _segments) that shares a label with its sentence, or that has no label
    at all (a bare value, e.g. the user's own query)."""
    segments = [
        (labels, [float(x) for x in NUMBER.findall(piece)])
        for piece, labels in _segments(sources)
    ]
    known = [v for _, values in segments for v in values]
    bad = []
    for line in text.split("\n"):
        for sentence in _SENTENCE.split(line):
            named = _labels(sentence)
            for written, token in _numbers(sentence):
                if "." not in token:
                    ok = _matches(token, known)
                else:
                    ok = any(
                        (not labels or labels & named) and _matches(token, values)
                        for labels, values in segments
                    )
                if not ok:
                    bad.append(written)
    return bad


def verdict_sentences(text: str) -> list[str]:
    """Sentences of `text` that state a test result in words (VERDICT_WORDS)."""
    return [
        sentence
        for line in text.split("\n")
        for sentence in _SENTENCE.split(line)
        if VERDICT_WORDS.search(sentence)
    ]


def _holds(sentence: str, bad: list[str]) -> bool:
    """Whether a sentence holds one of the numbers `bad`, as a whole token."""
    return any(
        re.search(r"(?<![\w.])" + re.escape(b) + r"(?![\w]|\.\d)", sentence)
        for b in bad
    )


def drop_sentences(text: str, bad: list[str]) -> str:
    """Last resort: remove the sentences that hold an unsupported number, line
    by line, so that the layout of the rest (headings, lists) is kept."""
    lines = []
    for line in text.split("\n"):
        keep = [s for s in _SENTENCE.split(line) if not _holds(s, bad)]
        if keep or not line.strip():
            lines.append(" ".join(keep))
    return "\n".join(lines)


def count_dropped(text: str, bad: list[str]) -> int:
    """Number of sentences `drop_sentences` removes."""
    return sum(
        _holds(s, bad) for line in text.split("\n") for s in _SENTENCE.split(line)
    )


def drop_listed(text: str, sentences: list[str]) -> str:
    """Remove the given sentences, line by line, keeping the layout."""
    lines = []
    for line in text.split("\n"):
        keep = [s for s in _SENTENCE.split(line) if s not in sentences]
        if keep or not line.strip():
            lines.append(" ".join(keep))
    return "\n".join(lines)


DROPPED_NOTE = (
    "\n\n({n} sentence(s) removed: they quoted numbers that the tools did not return.)"
)
"""Added to an answer of the question agent that lost sentences, so that a
gap in it (a missing list item) is explained."""

MISLABELLED_NOTE = (
    "\n\n({n} sentence(s) removed: they gave a forecast number under the name "
    "of another quantity (variance, volatility, VaR, ES).)"
)
"""Added to an answer that lost sentences to the label check."""

VERDICT_RETRY = (
    "{field} states test results in words ({words}). Do not: the report "
    "gives every test result from its p-value. Describe, without verdicts."
)


def is_source(part, series_text: str) -> bool:
    """Whether a message part may back a number written by the LLM."""
    if isinstance(part, ToolReturnPart):
        # recent pydantic-ai returns the validator's retry message as the
        # result of the output tool: it quotes the invented numbers
        return not part.tool_name.startswith("final_result")
    if isinstance(part, SystemPromptPart):
        # the raw series: almost any number would match one of its values
        return part.content != series_text
    return isinstance(part, UserPromptPart)


def sources(messages, series_text: str) -> str:
    """What the LLM was given, without the raw series nor the retry messages."""
    return "\n".join(
        str(part.content)
        for message in messages
        for part in message.parts
        if is_source(part, series_text)
    )
