"""Reads one line of Python calling TimeCopilot, without executing it.

The line is parsed (`ast`), never passed to `eval` or `exec`: only the methods,
arguments and constructors listed here are accepted, with literal values.
"""

import ast
from typing import Any

from timecopilot import EvalConfig
from timecopilot.models.utils.design import Design

ANALYZE_ARGS = {"h", "freq", "seasonality", "query", "target", "config"}
METHODS = {
    "analyze": ANALYZE_ARGS,
    "forecast": ANALYZE_ARGS,
    "estimate": {"target", "freq", "h", "models", "design"},
}
CONSTRUCTORS = {"EvalConfig": EvalConfig, "Design": Design}
EXAMPLE = 'tc.analyze(df, h=12, freq="MS")'


def _value(node: ast.expr) -> Any:
    if isinstance(node, ast.Call):
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if name not in CONSTRUCTORS or node.args:
            allowed = " and ".join(f"{c}(name=value)" for c in CONSTRUCTORS)
            raise ValueError(f"Only {allowed} can be called inside the line.")
        return CONSTRUCTORS[name](**_keywords(node))
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        raise ValueError(
            f"{ast.unparse(node)!r} is not a plain value (number, text, list…)."
        ) from None


def _keywords(call: ast.Call) -> dict[str, Any]:
    if any(k.arg is None for k in call.keywords):
        raise ValueError("** is not accepted.")
    return {str(k.arg): _value(k.value) for k in call.keywords}


def parse_line(line: str) -> tuple[str, str | None, dict[str, Any]]:
    """Read `tc.<method>(<data>, name=value, ...)`.

    Returns:
        The method, the data named in the line (None for `df`, the file of the
        visitor; else a link or a Yahoo Finance symbol) and the arguments.
    """
    try:
        body = ast.parse(line.strip()).body
    except (SyntaxError, ValueError, MemoryError, RecursionError) as error:
        raise ValueError(f"This is not valid Python: {error}") from None
    if len(body) != 1 or not isinstance(body[0], ast.Expr | ast.Assign):
        raise ValueError(f"Write a single call, for example {EXAMPLE}")
    call = body[0].value
    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Attribute)
        or not isinstance(call.func.value, ast.Name)
        or call.func.value.id != "tc"
        or call.func.attr not in METHODS
    ):
        methods = ", ".join(f"tc.{m}" for m in METHODS)
        raise ValueError(f"Only {methods} can be called, for example {EXAMPLE}")
    method = call.func.attr
    if len(call.args) != 1:
        raise ValueError(f"Give the data first, then name=value: {EXAMPLE}")
    kwargs = _keywords(call)
    if unknown := set(kwargs) - METHODS[method]:
        raise ValueError(
            f"tc.{method} does not accept {', '.join(sorted(unknown))} here. "
            f"Accepted: {', '.join(sorted(METHODS[method]))}."
        )
    data = call.args[0]
    if isinstance(data, ast.Name) and data.id == "df":
        return method, None, kwargs
    if isinstance(data, ast.Constant) and isinstance(data.value, str):
        return method, data.value, kwargs
    raise ValueError('The data is df (your file), "https://….csv" or "^FCHI".')
