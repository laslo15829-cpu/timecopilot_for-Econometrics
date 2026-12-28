"""Where the series come from: a CSV, values pasted in the question, a link to
a CSV or a Yahoo Finance symbol. Nothing here comes from an LLM."""

import csv
import io
import ipaddress
import re
import socket
from urllib.parse import urlsplit

import pandas as pd
import requests

MAX_BYTES = 10_000_000
MAX_ROWS = 50_000
MAX_SERIES = 20
DATE_NAMES = {
    "ds",
    "date",
    "dates",
    "datetime",
    "time",
    "timestamp",
    "year",
    "annee",
    "année",
}


def _numbers(column: pd.Series) -> pd.Series:
    """Numbers, also when they are written with a decimal comma."""
    if pd.api.types.is_numeric_dtype(column):
        return column
    text = column.astype("string").str.strip().str.replace(r"\s", "", regex=True)
    if not text.str.contains(".", regex=False).any():
        text = text.str.replace(",", ".", regex=False)
    numbers = pd.to_numeric(text, errors="coerce").astype(float)
    bad = numbers.isna() & text.notna() & ~text.str.lower().isin(["", "nan", "na"])
    if bad.any():
        raise ValueError(
            f"Column {column.name!r} holds {int(bad.sum())} values that are not "
            f"numbers, such as {column[bad].iloc[0]!r}."
        )
    return numbers


def _dates(column: pd.Series) -> tuple[pd.Series, str]:
    """Dates, and a note when day and month could not be told apart."""
    text = column.astype("string").str.strip()
    parts = text.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}")
    if parts.notna().all(axis=None):
        first, second = (parts[i].astype(int).max() for i in (0, 1))
        note = ""
        if first <= 12 and second <= 12:
            note = "Dates read as day/month/year."
        return pd.to_datetime(text, dayfirst=second <= 12, format="mixed"), note
    return pd.to_datetime(text, format="mixed"), ""


def _is(column: pd.Series, reader) -> bool:
    try:
        reader(column)
    except (ValueError, TypeError, OverflowError):
        return False
    return True


def read_csv(text: str, columns: dict | None = None) -> tuple[pd.DataFrame, str]:
    """The columns unique_id, ds, y (and the explanatory ones) of a CSV.

    Args:
        text: The content of the file; comma, semicolon or tab separated.
        columns: Roles of the columns: `ds`, `y`, `unique_id` and `exog` (a
            list). Those missing are found from the names and the values.

    Returns:
        The data, and a note on how it was read.
    """
    if len(text) > MAX_BYTES:
        raise ValueError(f"The file is over {MAX_BYTES // 1_000_000} MB.")
    if not text.strip():
        raise ValueError("The file is empty.")
    header = text.lstrip("\ufeff").lstrip().splitlines()[0]
    try:
        sep = csv.Sniffer().sniff(header, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    raw = pd.read_csv(io.StringIO(text.lstrip("\ufeff")), sep=sep)
    raw.columns = [str(c).strip() for c in raw.columns]
    if len(raw) > MAX_ROWS:
        raise ValueError(f"The file has {len(raw)} rows; the limit is {MAX_ROWS}.")

    roles = {k: v for k, v in (columns or {}).items() if v}
    exog = list(roles.get("exog", []))
    named = [c for c in (roles.get("ds"), roles.get("y"), roles.get("unique_id")) if c]
    if missing := [c for c in named + exog if c not in raw.columns]:
        raise ValueError(f"No column {missing} in the file: {list(raw.columns)}.")
    uid = roles.get("unique_id") or (
        "unique_id" if "unique_id" in raw.columns else None
    )
    ds = roles.get("ds") or next(
        (c for c in raw.columns if c.lower() in DATE_NAMES), None
    )
    if ds is None:
        texts = [c for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c])]
        ds = next((c for c in texts if c != uid and _is(raw[c], _dates)), None)
    if ds is None:
        raise ValueError(f"Which column holds the dates? {list(raw.columns)}")
    y = roles.get("y") or ("y" if "y" in raw.columns else None)
    if y is None:
        left = [c for c in raw.columns if c not in {ds, uid, *exog}]
        numeric = [c for c in left if _is(raw[c], _numbers)]
        if len(numeric) != 1:
            raise ValueError(f"Which column holds the values? {numeric or left}")
        y = numeric[0]
    if len({ds, y, uid, *exog}) != 3 + len(exog):
        raise ValueError("Each column can have only one role.")

    dates, date_note = _dates(raw[ds])
    df = pd.DataFrame({"ds": dates, "y": _numbers(raw[y])})
    df.insert(0, "unique_id", raw[uid].astype(str) if uid else y)
    for column in exog:
        df[column] = _numbers(raw[column])
    if df["ds"].isna().any():
        raise ValueError(f"Column {ds!r} holds rows without a date.")
    if df["unique_id"].nunique() > MAX_SERIES:
        raise ValueError(f"The limit is {MAX_SERIES} series per analysis.")
    note = f"{len(df)} rows, dates from {ds!r}, values from {y!r}."
    if unused := [c for c in raw.columns if c not in {ds, y, uid, *exog}]:
        note += f" Columns not used: {', '.join(unused)}."
    return df, f"{note} {date_note}".strip()


def read_link(url: str) -> tuple[pd.DataFrame, str]:
    """The CSV behind a public https link."""
    host = urlsplit(url).hostname
    if urlsplit(url).scheme != "https" or not host:
        raise ValueError("The link must start with https://")
    try:
        found = {str(info[4][0]) for info in socket.getaddrinfo(host, 443)}
    except socket.gaierror:
        raise ValueError(f"{host} was not found.") from None
    # a link must not reach the machine itself nor its private network
    if not all(ipaddress.ip_address(a).is_global for a in found):
        raise ValueError(f"{host} is not a public address.")
    try:
        with requests.get(url, timeout=30, stream=True, allow_redirects=False) as r:
            if r.status_code != 200:
                raise ValueError(f"The link answered {r.status_code}, not a file.")
            content = b""
            for chunk in r.iter_content(65_536):
                content += chunk
                if len(content) > MAX_BYTES:
                    raise ValueError(f"The file is over {MAX_BYTES // 1_000_000} MB.")
    except requests.RequestException:
        raise ValueError(f"{host} did not answer.") from None
    df, note = read_csv(content.decode("utf-8", errors="replace"))
    return df, f"Data from {url}. {note}"


def read_symbol(
    symbol: str, target: str, years: int | None = None
) -> tuple[pd.DataFrame, str]:
    """Daily prices of a Yahoo Finance symbol; their returns in percent for the
    variance target, which works on returns."""
    import yfinance

    try:
        ticker = yfinance.Ticker(symbol)
        prices = ticker.history(period=f"{min(max(years or 10, 1), 30)}y")
        close = prices["Close"].dropna()
    except Exception as error:  # yfinance raises many types, unlisted
        raise ValueError(f"Yahoo Finance did not answer for {symbol!r}.") from error
    if close.empty:
        raise ValueError(f"Yahoo Finance has no price for {symbol!r}.")
    name = ticker.history_metadata.get("longName") or symbol
    kind = "daily closing prices"
    if target == "variance":
        close = 100 * close.pct_change().dropna()
        kind = "daily returns in %, computed from the closing prices"
    ds = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    df = pd.DataFrame({"unique_id": symbol, "ds": ds, "y": close.to_numpy()})
    first, last = df["ds"].iloc[[0, -1]].dt.date
    return df, f"Yahoo Finance, {name} ({symbol}): {kind}, {first} to {last}."


def link_in(text: str) -> str | None:
    """The first https link of a question."""
    found = re.search(r"https://[^\s<>\"']+", text)
    return found.group().rstrip(".,;:!?)") if found else None


def pasted_in(text: str) -> tuple[str, str] | None:
    """The table pasted in a question (5 lines or more starting with a date),
    and the question without it."""
    row = re.compile(
        r"^\s*(\d{4}-\d{1,2}(-\d{1,2})?|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})"
        r"\s*[,;\t]\s*-?[\d.,]+\s*$"
    )
    lines = text.splitlines()
    rows = [line.strip() for line in lines if row.match(line)]
    if len(rows) < 5:
        return None
    sep = next(s for s in ";\t," if s in rows[0])
    question = "\n".join(line for line in lines if not row.match(line)).strip()
    return "\n".join([f"ds{sep}y", *rows]), question
