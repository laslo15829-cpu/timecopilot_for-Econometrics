import _warnings
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.agent import AgentRunResult

from ..evaluation import TARGETS, get_target, target_from_text
from ..models.utils.forecaster import (
    get_seasonality,
    maybe_convert_col_to_datetime,
    maybe_infer_freq,
)

warnings.simplefilter(
    action="ignore",
    category=FutureWarning,
)


def warn_user(message: str, stacklevel: int = 2) -> None:
    """warnings.warn that still works after `import tsfeatures`, which replaces
    warnings.warn with a function that does nothing."""
    _warnings.warn(message, UserWarning, stacklevel=stacklevel + 1)


def _fill_dates(df: pd.DataFrame, freq: str) -> tuple[pd.DataFrame, int]:
    """The dates missing inside each series (utilsforecast fill_gaps, from the
    first to the last date of the series), added with missing values, with a
    warning (a model of the level needs regular dates), and their number."""
    from utilsforecast.preprocessing import fill_gaps

    full = fill_gaps(df, freq=freq, start="per_serie", end="per_serie")
    added = len(full) - len(df)
    if added:
        warn_user(
            f"{added} missing date(s) inside the series added as missing values.",
            stacklevel=4,
        )
    full = full.sort_values(["unique_id", "ds"], kind="stable")
    return full.reset_index(drop=True), added


def split_exog(
    df: pd.DataFrame, h: int, freq: str, X_df: pd.DataFrame | None
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, str]:
    """Split the columns of `df` other than unique_id, ds and y (exogenous
    variables) from the series.

    With `X_df` (their values over the h forecast periods, known in advance:
    calendar, announced rates...), they are used as given. Without it, each
    column is lagged by h periods, so that a forecast at any horizon up to h
    only uses values observed before it; the first h periods of each series,
    which have no lagged value, are dropped. No future value is ever
    extrapolated.

    Returns:
        the series (unique_id, ds, y), the exogenous columns aligned with it
        (None without any), their values over the h forecast periods, and a
        note on how they are used.
    """
    cols = [c for c in df.columns if c not in ("unique_id", "ds", "y")]
    if not cols:
        if X_df is not None:
            raise ValueError("X_df was given, but df has no exogenous column.")
        return df, None, None, ""
    text = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    if text:
        raise ValueError(
            f"Exogenous columns must be numeric; {text} are not. Remove or encode "
            "them before the analysis."
        )
    keys = ["unique_id", "ds"]
    if X_df is not None:
        X_df = maybe_convert_col_to_datetime(X_df.copy(), "ds")
        missing = [c for c in cols if c not in X_df.columns]
        if missing:
            raise ValueError(f"X_df lacks the exogenous columns {missing}.")
        counts = X_df.groupby("unique_id").size()
        last = df.groupby("unique_id")["ds"].max()
        first = X_df.groupby("unique_id")["ds"].min()
        if (
            set(counts.index) != set(last.index)
            or (counts != h).any()
            or (first.reindex(last.index) <= last).any()
        ):
            raise ValueError(
                f"X_df must hold, for every series, the {h} periods after its "
                "last date."
            )
        future = X_df[keys + cols].sort_values(keys).reset_index(drop=True)
        note = f"Exogenous columns {cols}: future values given by the user (X_df)."
        return df[[*keys, "y"]], df[keys + cols], future, note
    offset = pd.tseries.frequencies.to_offset(freq)
    lagged = df.copy()
    lagged[cols] = df.groupby("unique_id")[cols].shift(h)
    lagged = lagged[df.groupby("unique_id").cumcount() >= h].reset_index(drop=True)
    tail = df.groupby("unique_id", sort=False).tail(h)
    future = tail[keys + cols].copy()
    future["ds"] = tail["ds"] + h * offset
    note = (
        f"Exogenous columns {cols}: no future values given (X_df), so each is "
        f"lagged by h={h} periods; the first {h} periods are dropped."
    )
    warn_user(note, stacklevel=4)
    return (
        lagged[[*keys, "y"]],
        lagged[keys + cols],
        future.reset_index(drop=True),
        note,
    )


class DatasetParams(BaseModel):
    # TODO: make these required
    freq: str | None = Field(description="The frequency of the data", default=None)
    h: int | None = Field(description="The number of periods to forecast", default=None)
    seasonality: int | None = Field(
        description="The seasonal period of the data", default=None
    )
    target: str | None = Field(
        description=(
            '"variance" if the user asks about volatility, variance, risk or VaR; '
            '"mean" if they ask about the level of the series; None otherwise'
        ),
        default=None,
    )


class ExperimentDatasetParser:
    """
    Agent that parses the dataset parameters from the user's query and df.
    """

    parser_agent: Agent[None, DatasetParams]

    def __init__(self, **kwargs):
        self.system_prompt = """
        You are an expert forecasting assistant.

        Your task is to analyze a user's natural language question 
        and extract all relevant
        forecasting parameters into a JSON object.

        Always produce only JSON, with no extra explanations.

        Extract the following fields if they appear in the user's text:

        - h: number of periods to forecast (integer). E.g. “12 months,” “next 30 days.”
        - freq: frequency of the data (string). It's usually a pandas frequency string.
        - seasonality: seasonal period (integer), e.g. 7, 12, 52.
        - target: "variance" if the user asks about volatility, variance, risk
          or VaR of returns; "mean" if they ask about the level of the series.

        If any parameter is not mentioned, use None.

        The user can provide a head of the time series, use it to infer the frequency
        if it's not provided, or to assign the correct frequency.
        """

        self.parser_agent = Agent(
            output_type=DatasetParams,
            system_prompt=self.system_prompt,
            **kwargs,
        )

    @staticmethod
    def read_df(path: str | Path) -> pd.DataFrame:
        path_str = str(path)
        suffix = Path(path_str).suffix.lstrip(".")
        read_fn_name = f"read_{suffix}"
        if not hasattr(pd, read_fn_name):
            raise ValueError(f"Unsupported file extension: .{suffix}")
        read_fn: Callable = getattr(pd, read_fn_name)
        read_kwargs: dict[str, Any] = {}
        if path_str.startswith(("http://", "https://")):
            import io

            import requests

            headers = {"User-Agent": "Mozilla/5.0"}
            resp = requests.get(path_str, headers=headers, timeout=30)
            resp.raise_for_status()

            if suffix in {"csv", "txt"}:
                df = read_fn(io.StringIO(resp.text))  # type: ignore[arg-type]
            elif suffix in {"parquet"}:
                import pyarrow as pa  # noqa: WPS433

                table = pa.ipc.open_file(pa.BufferReader(resp.content)).read_all()
                df = table.to_pandas()
            else:
                df = read_fn(io.BytesIO(resp.content))  # type: ignore[arg-type]
        else:
            df = read_fn(path_str, **read_kwargs)
        return df

    @staticmethod
    def _validate_df(df: pd.DataFrame | str | Path) -> pd.DataFrame:
        if isinstance(df, str | Path):
            df = ExperimentDatasetParser.read_df(df)
        if "unique_id" not in df.columns:
            df["unique_id"] = "series_0"
        df = maybe_convert_col_to_datetime(df, "ds")
        # Every split (last days for the test, windows before them) assumes
        # time order: sort, and warn about repeated dates.
        dup = df.duplicated(["unique_id", "ds"])
        if dup.any():
            ids = ", ".join(map(str, df.loc[dup, "unique_id"].unique()[:5]))
            warn_user(
                f"{int(dup.sum())} repeated dates (series {ids}): check the data.",
                stacklevel=3,
            )
        return df.sort_values(["unique_id", "ds"], kind="stable").reset_index(drop=True)

    @staticmethod
    def _finalize_params(
        params: DatasetParams,
        df: pd.DataFrame,
        target: str | None = None,
        query: str | None = None,
        X_df: pd.DataFrame | None = None,
    ) -> "ExperimentDataset":
        params.freq = params.freq or maybe_infer_freq(df, freq=None)
        params.seasonality = params.seasonality or get_seasonality(params.freq)
        params.h = params.h or 2 * params.seasonality
        params.target, note = ExperimentDatasetParser._resolve_target(
            target, query, params.target
        )
        dates_added = 0
        if get_target(params.target).complete_dates:
            df, dates_added = _fill_dates(df, params.freq)
        y_df, exog_df, future, exog_note = split_exog(df, params.h, params.freq, X_df)
        return ExperimentDataset(
            df=y_df,
            target_note=note,
            exog_df=exog_df,
            X_df=future,
            exog_note=exog_note,
            dates_added=dates_added,
            raw_df=df,
            raw_X_df=X_df,
            **params.dict(),
        )

    @staticmethod
    def _resolve_target(
        explicit: str | None, query: str | None, from_llm: str | None
    ) -> tuple[str, str]:
        """The target, and a note when two readings of the input disagree.

        Priority: the explicit argument, then the target's keywords in the
        query (deterministic), then the LLM's reading of the query, then
        "mean". An unknown explicit target raises ValueError; an unknown
        reading by the LLM is ignored.
        """
        if explicit is not None:
            explicit = get_target(explicit.strip().lower()).name
        llm = (from_llm or "").strip().lower()
        readings = {
            "the target argument": explicit,
            "the query's keywords": target_from_text(query),
            "the LLM's reading of the query": llm if llm in TARGETS else None,
        }
        found = {source: name for source, name in readings.items() if name}
        if not found:
            return "mean", ""
        source, chosen = next(iter(found.items()))
        others = [f"{s} names {n!r}" for s, n in found.items() if n != chosen]
        if not others:
            return chosen, ""
        note = (
            f"Target {chosen!r} taken from {source}, but "
            + " and ".join(others)
            + f". Using {chosen!r}; pass target= to choose."
        )
        warn_user(note, stacklevel=4)
        return chosen, note

    @staticmethod
    def _build_params(
        freq: str | None,
        h: int | None,
        seasonality: int | None,
        query: str | None,
        agent_result: AgentRunResult[DatasetParams] | None,
    ) -> DatasetParams:
        if query and agent_result:
            # passed by user
            # have higher priority than agent_result
            params = agent_result.output
            params.freq = freq or params.freq
            params.seasonality = seasonality or params.seasonality
            params.h = h or params.h
        else:
            params = DatasetParams(freq=freq, h=h, seasonality=seasonality)
        return params

    def parse(
        self,
        df: pd.DataFrame | str | Path,
        freq: str | None = None,
        h: int | None = None,
        seasonality: int | None = None,
        query: str | None = None,
        target: str | None = None,
        X_df: pd.DataFrame | None = None,
    ) -> "ExperimentDataset":
        df = self._validate_df(df)
        agent_result = (
            self.parser_agent.run_sync(user_prompt=f"User query: {query}")
            if query
            else None
        )
        params = self._build_params(freq, h, seasonality, query, agent_result)
        return self._finalize_params(params, df, target, query, X_df)

    async def parse_async(
        self,
        df: pd.DataFrame | str | Path,
        freq: str | None = None,
        h: int | None = None,
        seasonality: int | None = None,
        query: str | None = None,
        target: str | None = None,
        X_df: pd.DataFrame | None = None,
    ) -> "ExperimentDataset":
        df = self._validate_df(df)
        agent_result = (
            await self.parser_agent.run(user_prompt=f"User query: {query}")
            if query
            else None
        )
        params = self._build_params(freq, h, seasonality, query, agent_result)
        return self._finalize_params(params, df, target, query, X_df)


@dataclass
class ExperimentDataset:
    df: pd.DataFrame
    freq: str
    h: int
    seasonality: int
    target: str = "mean"
    target_note: str = ""
    """Set when two readings of the input name different targets (see
    ExperimentDatasetParser._resolve_target); added to the report."""
    exog_df: pd.DataFrame | None = None
    """Exogenous columns aligned with `df` (unique_id, ds, then one column
    each), None without exogenous variables. See `split_exog`."""
    X_df: pd.DataFrame | None = None
    """Their values over the h forecast periods (given by the user, or the
    last h observed values when the columns are lagged by h)."""
    exog_note: str = ""
    """How the exogenous columns are used; added to the comparison text."""
    dates_added: int = 0
    """Dates missing inside the series and added with missing values before
    anything else (see _fill_dates; mean only). Written in the report."""
    raw_df: pd.DataFrame | None = None
    """The input as given (with its exogenous columns), to analyze it again."""
    raw_X_df: pd.DataFrame | None = None
    """The future exogenous values as given by the user (None if not given)."""
    time_budget: float | None = None
    """Seconds allowed on top of the models always compared (None: no limit).
    Set by the agent."""
    deadline: float | None = None
    """time.perf_counter() value at the end of that budget, set by the
    comparison; the VaR backtest or the anomaly detection of an optional model
    stops there."""
    cv: pd.DataFrame | None = None
    """Mean target: the forecasts of every window of the comparison, set by it."""
    n_windows: int = 5
    """Mean target: rolling windows of the comparison (EvalConfig.n_windows,
    set by the agent)."""
    test_days: int = 250
    """Variance target: one-day-ahead forecasts of the comparison and of the
    VaR backtest (EvalConfig.test_days, set by the agent)."""
    max_fallback_share: float = 0.05
    """Variance target: share of days in fallback above which a model is not
    ranked (EvalConfig.max_fallback_share, set by the agent)."""

    @property
    def input_df(self) -> pd.DataFrame:
        """The input as given, with its exogenous columns (to analyze again)."""
        return self.df if self.raw_df is None else self.raw_df

    def evaluate_forecast_df(
        self,
        forecast_df: pd.DataFrame,
        models: list[str],
    ) -> pd.DataFrame:
        """
        Parameters
        ----------
        forecast_df : pd.DataFrame
            df should have columns: unique_id, ds, cutoff, y, and models
        """
        spec = get_target(self.target)
        return spec.score(forecast_df, self.df, models, self.seasonality)


@dataclass
class ForecastDataset:
    forecast_df: pd.DataFrame
    time_df: pd.DataFrame

    @classmethod
    def from_dir(cls, dir: str | Path):
        dir_ = Path(dir)
        forecast_df = pd.read_parquet(dir_ / "forecast_df.parquet")
        time_df = pd.read_parquet(dir_ / "time_df.parquet")
        return cls(forecast_df=forecast_df, time_df=time_df)

    @staticmethod
    def is_forecast_ready(dir: str | Path):
        dir_ = Path(dir)
        forecast_path = dir_ / "forecast_df.parquet"
        time_path = dir_ / "time_df.parquet"
        return forecast_path.exists() and time_path.exists()

    def save_to_dir(self, dir: str | Path):
        dir_ = Path(dir)
        dir_.mkdir(parents=True, exist_ok=True)
        self.forecast_df.to_parquet(dir_ / "forecast_df.parquet")
        self.time_df.to_parquet(dir_ / "time_df.parquet")
