"""The settings of an evaluation, in one place.

`EvalConfig` gathers what the comparison of the models depends on: the
windows of the mean target, the days of the variance target, the time budget
of each target and the threshold of failed estimations. Its defaults are the
behaviour of the package; an analysis is reproduced by passing the same
`EvalConfig` again. The config of a run is attached to its result
(`result.config`) and written at the top of its report.

    from timecopilot import EvalConfig, TimeCopilot

    tc = TimeCopilot(llm="openai:gpt-4o-mini", config=EvalConfig(n_windows=8))
    result = tc.analyze(df, h=12, freq="MS")
    result.config  # EvalConfig(n_windows=8, ...)
"""

from dataclasses import asdict, dataclass, replace

from . import mean, variance


@dataclass(frozen=True)
class EvalConfig:
    n_windows: int = mean.N_WINDOWS
    """Mean target: rolling cross-validation windows of h periods (the last
    one scores the chosen model). Fewer when the series is too short."""
    test_days: int = variance.TEST_DAYS
    """Variance target: one-day-ahead forecasts of the comparison, and as many
    for the VaR backtest after it."""
    time_budget_mean: float | None = mean.TIME_BUDGET
    """Mean target: seconds allowed to the optional models (machine learning,
    neural, foundation) on top of the models always compared, which always
    run in full. None or float("inf"): no limit."""
    time_budget_variance: float | None = variance.TIME_BUDGET
    """Variance target: the same, shared with the VaR backtest."""
    max_fallback_share: float = variance.MAX_FALLBACK_SHARE
    """Variance target: a model whose estimation failed on more than this
    share of the days of the comparison is not ranked."""

    def __post_init__(self):
        if self.n_windows < 1:
            raise ValueError("n_windows must be 1 or more.")
        if self.test_days < 50:
            raise ValueError("test_days must be 50 or more.")
        if not 0 <= self.max_fallback_share <= 1:
            raise ValueError("max_fallback_share must be between 0 and 1.")

    def time_budget(self, target: str) -> float | None:
        """The time budget of a target."""
        return self.time_budget_mean if target == "mean" else self.time_budget_variance

    def with_time_budget(self, seconds: float | None) -> "EvalConfig":
        """The same config with one budget for both targets (the `time_budget`
        argument of TimeCopilot)."""
        return replace(self, time_budget_mean=seconds, time_budget_variance=seconds)

    def apply(self, dataset) -> None:
        """Write the settings on the dataset of a run, where the evaluation
        functions read them."""
        dataset.n_windows = self.n_windows
        dataset.test_days = self.test_days
        dataset.time_budget = self.time_budget(dataset.target)
        dataset.max_fallback_share = self.max_fallback_share

    def text(self) -> str:
        """One line for the report."""
        values = ", ".join(f"{k}={v}" for k, v in asdict(self).items())
        return f"Evaluation settings: EvalConfig({values})."
