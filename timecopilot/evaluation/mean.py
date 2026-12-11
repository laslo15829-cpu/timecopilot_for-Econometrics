"""Evaluation of the mean target: MASE against SeasonalNaive, anomalies from
the prediction intervals."""

from functools import partial

import pandas as pd
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mase

from ..forecaster import TimeCopilotForecaster
from .measures import check_no_nan

BASELINE = "SeasonalNaive"
METRIC = "MASE"
INSTRUCTIONS = ""
"""What the LLM is told on top of the system prompt ("" : nothing)."""
QUERY_NOTE = ""
"""Added to the tables given to the question agent ("" : nothing)."""


def check_input(df: pd.DataFrame) -> str:
    """No check for the mean target."""
    return ""


def history(dataset) -> pd.DataFrame:
    """The series without the last h values, which the cross-validation
    forecasts: the features use only this part."""
    df = dataset.df
    return df[df.groupby("unique_id").cumcount(ascending=False) >= dataset.h]


def score(forecast_df, train_df, models, seasonality) -> pd.DataFrame:
    """MASE of each model, per series and cutoff."""
    check_no_nan(forecast_df, models)
    metric = partial(mase, seasonality=seasonality)
    return evaluate(df=forecast_df, train_df=train_df, metrics=[metric], models=models)


def compare(
    dataset, models, time_budget: float | None = None
) -> tuple[pd.DataFrame, None, str]:
    """Cross-validation of the models: MASE averaged over the series.
    `time_budget` is not used: the mean target has no optional models.

    Returns:
        eval_df, no one-step forecasts (None), and no extra text ("").
    """
    cv = TimeCopilotForecaster(models=models).cross_validation(
        df=dataset.df, h=dataset.h, freq=dataset.freq
    )
    aliases = [m.alias for m in models]
    eval_df = score(cv, dataset.df, aliases, dataset.seasonality)
    return eval_df.groupby(["metric"], as_index=False).mean(numeric_only=True), None, ""


def forecast(dataset, model) -> tuple[pd.DataFrame, None, str]:
    """Point forecast of one model. Returns fcst_df, no fits, no extra text."""
    fcst_df = TimeCopilotForecaster(models=[model]).forecast(
        df=dataset.df, h=dataset.h, freq=dataset.freq
    )
    return fcst_df, None, ""


def detect(dataset, model, level: int) -> tuple[pd.DataFrame, str]:
    """Points outside the model's prediction interval at `level`."""
    anomalies_df = model.detect_anomalies(df=dataset.df, freq=dataset.freq, level=level)
    alias = model.alias
    anomaly_count = anomalies_df[f"{alias}-anomaly"].sum()
    total_points = len(anomalies_df)
    anomaly_rate = (anomaly_count / total_points) * 100 if total_points > 0 else 0
    output = (
        f"Anomaly detection completed using {alias} model. "
        f"Found {anomaly_count} anomalies out of {total_points} data points "
        f"({anomaly_rate:.1f}% anomaly rate) at {level}% confidence level. "
        f"Anomalies are flagged in the '{alias}-anomaly' column."
    )
    if anomaly_count > 0:
        anomalies = anomalies_df[anomalies_df[f"{alias}-anomaly"]]
        timestamps = list(anomalies["ds"].dt.strftime("%Y-%m-%d").head(10))
        output += f" Anomalies detected at timestamps: {timestamps}"
        if len(anomalies) > 10:
            output += f" and {len(anomalies) - 10} more."
    return anomalies_df, output


def factual_text(result) -> dict[str, str]:
    """Report fields rewritten from the numbers only (no LLM text)."""
    out = {}
    if result.features_df is not None and not result.features_df.empty:
        out["tsfeatures_analysis"] = "\n".join(
            f"{uid}: " + ", ".join(f"{k}={v:.4g}" for k, v in row.items())
            for uid, row in result.features_df.iterrows()
        )
    if result.eval_df is not None:
        scores = result.eval_df.drop(columns="metric").iloc[0].sort_values()
        model = result.output.selected_model
        values = ", ".join(f"{m}={v:.4f}" for m, v in scores.items())
        out["model_comparison"] = (
            f"{METRIC} (lower is better): {values}. Lowest: {scores.index[0]}."
        )
        out["reason_for_selection"] = (
            f"{model} has a {METRIC} of {scores[model]:.4f}, against "
            f"{scores[BASELINE]:.4f} for the {BASELINE} baseline."
        )
    if result.anomalies_df is not None:
        n = len(result.anomalies_df)
        out["anomaly_analysis"] = "; ".join(
            f"{c.removesuffix('-anomaly')}: {int(result.anomalies_df[c].sum())} "
            f"anomalies out of {n} points"
            for c in result.anomalies_df.columns
            if c.endswith("-anomaly")
        )
    return out


def report(result) -> str:
    """Markdown report of a mean analysis, from the numbers only (no LLM text)."""
    out = result.output
    lines = [f"# Forecast report: {out.selected_model}", ""]
    lines += ["## Data", out.tsfeatures_analysis, ""]
    lines += [f"## Model comparison ({METRIC}, lower is better)"]
    if result.eval_df is not None:
        lines += ["```", result.eval_df.to_string(index=False), "```"]
    lines += [out.model_comparison, ""]
    lines += ["## Selected model", out.reason_for_selection, ""]
    lines += ["## Forecast"]
    if result.fcst_df is not None:
        lines += ["```", result.fcst_df.to_string(index=False), "```"]
    lines += ["", "## Anomalies", out.anomaly_analysis]
    return "\n".join(lines)


def plot(df, fcst_df, models, anomalies_df=None):
    """The series and the forecasts of `models` (TimeCopilot's own plot)."""
    from ..models.utils.forecaster import Forecaster

    return Forecaster.plot(
        df=df, forecasts_df=fcst_df, models=models, engine="matplotlib", max_ids=5
    )
