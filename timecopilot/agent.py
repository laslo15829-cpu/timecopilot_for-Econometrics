from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any, cast

import pandas as pd
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.agent import AgentRunResult
from pydantic_ai.models import Model
from pydantic_ai.result import StreamedRunResult
from tsfeatures import (
    acf_features,
    arch_stat,
    crossing_points,
    entropy,
    flat_spots,
    heterogeneity,
    holt_parameters,
    hurst,
    hw_parameters,
    lumpiness,
    nonlinearity,
    pacf_features,
    series_length,
    stability,
    stl_features,
    unitroot_kpss,
    unitroot_pp,
)
from tsfeatures.tsfeatures import _get_feats

from . import guards as _guards
from .evaluation import TARGETS, EstimationResult, EvalConfig, get_target
from .evaluation import estimation as _estimation
from .forecaster import Forecaster
from .guards import DROPPED_NOTE, MISLABELLED_NOTE
from .guards import count_dropped as _count_dropped
from .guards import drop_listed as _drop_listed
from .guards import drop_sentences as _drop_sentences
from .guards import unsupported_numbers as _unsupported_numbers
from .models import foundation
from .models.adapters.sktime import SKTimeAdapter
from .models.econometrics import (
    ARDL,
    SARIMAX,
    VAR,
    VECM,
    DynamicFactor,
    UnobservedComponentsX,
)
from .models.ml import (
    AutoCatboost,
    AutoCatboostVol,
    AutoElasticNet,
    AutoElasticNetVol,
    AutoLasso,
    AutoLassoVol,
    AutoLGBM,
    AutoLGBMVol,
    AutoLinearRegression,
    AutoLinearRegressionVol,
    AutoRandomForest,
    AutoRandomForestVol,
    AutoRidge,
    AutoRidgeVol,
    AutoXGBoost,
    AutoXGBoostVol,
)
from .models.neural import (
    AutoDeepAR,
    AutoDeepARVol,
    AutoNBEATS,
    AutoNBEATSVol,
    AutoNHITS,
    AutoNHITSVol,
    AutoPatchTST,
    AutoPatchTSTVol,
    AutoTFT,
    AutoTFTVol,
)
from .models.panel import IV2SLS, OLSX, DoubleMLPLR, LinearDMLCATE, PanelFE
from .models.prophet import Prophet
from .models.stats import (
    ADIDA,
    APARCH,
    ARGARCH,
    EGARCH,
    EWMA,
    FIGARCH,
    GARCH,
    GJRGARCH,
    HARCH,
    HARGARCH,
    IMAPA,
    MSTL,
    TARCH,
    AutoARIMA,
    AutoARIMAVol,
    AutoCES,
    AutoCESVol,
    AutoETS,
    AutoETSVol,
    AutoGARCH,
    ConstantVariance,
    CrostonClassic,
    DynamicOptimizedTheta,
    DynamicOptimizedThetaVol,
    GARCHInMean,
    HistoricAverage,
    MIDASHyperbolic,
    RiskMetrics2006,
    SeasonalNaive,
    StochVol,
    Theta,
    ThetaVol,
    ZeroModel,
)
from .models.utils.design import Design
from .models.utils.forecaster import maybe_infer_freq
from .models.utils.preprocessing import BoxCox
from .report import (
    AnalysisResult,
    ForecastAgentOutput,
    _show_in_notebook,
    _transform_anomalies_to_text,
    _transform_eval_to_text,
    _transform_fcst_to_text,
    _transform_features_to_text,
    _transform_time_series_to_text,
)
from .utils.experiment_handler import (
    ExperimentDataset,
    ExperimentDatasetParser,
    warn_user,
)

FOUNDATION_MODELS = [
    name
    for name in (
        "Chronos",
        "TimesFM",
        "Moirai",
        "TiRex",
        "Toto",
        "Sundial",
        "FlowState",
        "PatchTSTFM",
        "Timestral",
        "Tabby",
        "Tafsut",
        "T0",
        "Kumo",
        "Simons",
        "CIProto",
        "TimeH2O",
    )
    if hasattr(foundation, name)
]
"""The foundation models of both default lists: those available on this Python
version (timecopilot/models/foundation/__init__.py imports each one only where
its package supports the running Python, e.g. Sundial below 3.13). TimeGPT and
TabPFN are not among them: they need an account."""

DEFAULT_MODELS: list[Forecaster] = [
    ADIDA(),
    AutoARIMA(),
    AutoCES(),
    AutoETS(),
    CrostonClassic(),
    DynamicOptimizedTheta(),
    HistoricAverage(),
    IMAPA(),
    SeasonalNaive(),
    Theta(),
    ZeroModel(),
    Prophet(),
    # preprocessing learned in each fit: seasonal adjustment (STL), and the
    # Box-Cox transform (Guerrero's lambda) under the models of forecasting
    # practice that use it (Hyndman and Athanasopoulos, FPP, 5.1 and 9.10)
    MSTL(),
    BoxCox(AutoARIMA()),
    BoxCox(AutoETS()),
    BoxCox(Theta()),
    # econometric models of the level, with exogenous regressors (statsmodels)
    SARIMAX(),
    ARDL(),
    UnobservedComponentsX(),
    # multivariate models: the series of a panel jointly (left out with one
    # series); VARMA is not compared by default (slow, often not identified)
    VAR(),
    VECM(),
    DynamicFactor(),
    # machine learning
    AutoLGBM(),
    AutoXGBoost(),
    AutoCatboost(),
    AutoRandomForest(),
    AutoLinearRegression(),
    AutoRidge(),
    AutoLasso(),
    AutoElasticNet(),
    # neural networks, with a search short enough for the time budget
    AutoNHITS().quick(),
    AutoNBEATS().quick(),
    AutoPatchTST().quick(),
    AutoTFT().quick(),
    AutoDeepAR().quick(),
    # foundation models
    *(getattr(foundation, name)(alias=name) for name in FOUNDATION_MODELS),
    # estimators (estimate only, left out of the forecast comparison); the
    # causal ones need design=Design(...)
    PanelFE(),
    IV2SLS(),
    OLSX(),
    DoubleMLPLR(),
    LinearDMLCATE(),
]
"""Every model of the mean of the zoo that runs on this Python version. The
comparison always takes those that are not `optional`; the LLM adds optional
ones (ML, neural, foundation) within the agent's time budget."""

DEFAULT_VARIANCE_MODELS: list[Forecaster] = [
    # arch and statsmodels
    GARCH(),
    GJRGARCH(),
    TARCH(),
    EGARCH(),
    APARCH(),
    FIGARCH(),
    AutoGARCH(),
    ARGARCH(),
    HARGARCH(),
    GARCHInMean(),
    HARCH(),
    MIDASHyperbolic(),
    RiskMetrics2006(),
    EWMA(),
    ConstantVariance(),
    StochVol(),
    # log(r**2) envelope: statistical models
    AutoARIMAVol(),
    AutoETSVol(),
    AutoCESVol(),
    ThetaVol(),
    DynamicOptimizedThetaVol(),
    # log(r**2) envelope: machine learning
    AutoLGBMVol(),
    AutoXGBoostVol(),
    AutoCatboostVol(),
    AutoRandomForestVol(),
    AutoLinearRegressionVol(),
    AutoRidgeVol(),
    AutoLassoVol(),
    AutoElasticNetVol(),
    # log(r**2) envelope: neural networks
    AutoNHITSVol(),
    AutoNBEATSVol(),
    AutoPatchTSTVol(),
    AutoTFTVol(),
    AutoDeepARVol(),
    # log(r**2) envelope: foundation models
    *(getattr(foundation, f"{name}Vol")() for name in FOUNDATION_MODELS),
]
"""Every variance model of the zoo that runs on this Python version. The
comparison always takes those that are not `optional` (arch, statsmodels,
statistical models); the LLM adds optional ones (ML, neural, foundation)
within the agent's time budget."""

TSFEATURES: dict[str, Callable] = {
    "acf_features": acf_features,
    "arch_stat": arch_stat,
    "crossing_points": crossing_points,
    "entropy": entropy,
    "flat_spots": flat_spots,
    "heterogeneity": heterogeneity,
    "holt_parameters": holt_parameters,
    "lumpiness": lumpiness,
    "nonlinearity": nonlinearity,
    "pacf_features": pacf_features,
    "stl_features": stl_features,
    "stability": stability,
    "hw_parameters": hw_parameters,
    "unitroot_kpss": unitroot_kpss,
    "unitroot_pp": unitroot_pp,
    "series_length": series_length,
    "hurst": hurst,
}


def _sources(ctx) -> str:
    """What the LLM was given, without the raw series nor the retry messages."""
    return _guards.sources(ctx.messages, _transform_time_series_to_text(ctx.deps.df))


def _is_sktime_forecaster(obj: object) -> bool:
    """
    Helper function for checking if an object is an sktime model by checking if
    sktime's BaseForecaster class is in its inheritance tree.
    """
    mro_types = type(obj).__mro__
    for t in mro_types:
        if t.__name__ == "BaseForecaster" and "sktime" in t.__module__:
            return True
    return False


class TimeCopilot:
    """
    TimeCopilot: an LLM agent that forecasts and explains time series, with
    every number computed by the code.

    - `analyze` (alias `forecast`): compares the models of a target, forecasts
      with the best one and detects anomalies. `target="mean"` forecasts the
      level of the series (MASE, SeasonalNaive baseline); `target="variance"`
      forecasts the conditional variance of returns, with sigma, the 99% VaR
      and ES and their backtest (QLIKE, EWMA baseline). The result carries
      the tables, a markdown `report` and `plot()`.
    - `query`: follow-up questions on the last analysis; sentences that quote
      numbers no tool returned are removed.
    - `estimate`: each model estimated on all the data, without forecast
      evaluation and without calling the LLM (coefficients, standard errors,
      p-values, fit statistics, residual and input tests).

    What depends on the target is read from `TARGETS`
    (timecopilot.evaluation.targets); the models declare their targets and
    abilities with class tags (see timecopilot.models.utils.forecaster).
    """

    # Tool organization by workflow
    FORECASTING_TOOLS = ["tsfeatures_tool", "cross_validation_tool", "forecast_tool"]
    ANOMALY_TOOLS = ["tsfeatures_tool", "detect_anomalies_tool"]
    VISUALIZATION_TOOLS = ["plot_tool"]
    SHARED_TOOLS = ["tsfeatures_tool"]  # Used across multiple workflows

    def __init__(
        self,
        llm: str | Model,
        forecasters: list[Forecaster] | None = None,
        time_budget: float | None = None,
        config: EvalConfig | None = None,
        **kwargs: Any,
    ):
        """
        Args:
            llm: The LLM to use.
            forecasters: A list of forecasters to use. If not provided,
                TimeCopilot will use the default forecasters.
            time_budget: Seconds allowed on top of the models that are not
                optional, which always run in full: the optional ones (ML,
                neural, foundation) and the VaR backtest stop in time, and the
                models skipped are named in the result. None: the budget of
                `config` (7 minutes for each target by default);
                float("inf"): no limit. Sets both targets' budget.
            config: The settings of the evaluation (windows, days, time
                budgets, threshold of failed estimations): see EvalConfig.
                None: the defaults. `analyze(config=...)` overrides it for
                one run.
            **kwargs: Additional keyword arguments to pass to the agent.
        """
        self.time_budget = time_budget
        self.config = config or EvalConfig()

        if forecasters is None:
            forecasters = DEFAULT_MODELS + DEFAULT_VARIANCE_MODELS
        combined_forecasters = []
        sktime_forecasters = []
        for f in forecasters:
            if _is_sktime_forecaster(f):
                sktime_forecasters.append(f)
            else:
                combined_forecasters.append(f)
        type_counts: dict[str, int] = {}
        for f in sktime_forecasters:
            alias = "sktime." + type(f).__name__
            if type(f).__name__ in type_counts:
                type_counts[type(f).__name__] += 1
                alias += f"_{type_counts[type(f).__name__]}"
            else:
                type_counts[type(f).__name__] = 1
            adapted = SKTimeAdapter(f, alias=alias)
            combined_forecasters.append(adapted)
        forecasters = combined_forecasters
        # One zoo, one dictionary per target: a model is in every target it
        # declares in supported_targets. The baseline of each target is added.
        self.models_by_target: dict[str, dict[str, Forecaster]] = {}
        for name, spec in TARGETS.items():
            models = {f.alias: f for f in forecasters if name in f.supported_targets}
            if spec.baseline not in models:
                models[spec.baseline] = spec.make_baseline()
            self.models_by_target[name] = models
        self.forecasters = self.models_by_target["mean"]
        # the estimators that do not forecast (panels, IV, DML) run only in
        # estimate: the forecasting agent is not offered them
        forecasting = [a for a, m in self.forecasters.items() if m.forecasts]
        self.system_prompt = f"""
        You're a forecasting expert. You will be given a time series 
        as a list of numbers and your task is to determine the best model for it. 
        You have access to the following tools:

        1. tsfeatures_tool: Calculates time series features to help 
        with model selection.
        Available features are: {", ".join(TSFEATURES.keys())}

        2. cross_validation_tool: Performs cross-validation for one or more models.
        Takes a list of model names and returns their cross-validation results.
        Available models are: {", ".join(forecasting)}

        3. forecast_tool: Generates forecasts using a selected model.
        Takes a model name and returns forecasted values.

        4. detect_anomalies_tool: Detects anomalies using the best performing model.
        Takes a model name and confidence level, returns anomaly detection results.

        You MUST complete all four steps and use all four tools in order:

        1. Time Series Feature Analysis (REQUIRED - use tsfeatures_tool):
           - ALWAYS call tsfeatures_tool first with a focused set of key features
           - Calculate time series features to identify characteristics (trend, 
                seasonality, stationarity, etc.)
           - Use these insights to guide efficient model selection
           - Focus on features that directly inform model choice

        2. Model Selection and Evaluation (REQUIRED - use cross_validation_tool):
           - ALWAYS call cross_validation_tool with multiple models
           - IMPORTANT: Check if user has requested specific models in their query
           - If user mentioned specific models (e.g., "try Chronos and ARIMA"), 
             PRIORITIZE those models in cross-validation
           - If no specific models mentioned, start with simple models that can 
             potentially beat seasonal naive
           - Select additional candidate models based on the time series 
                values and features
           - Document each model's technical details and assumptions
           - Explain why these models are suitable for the identified features
           - If initial models don't beat seasonal naive, try more complex models
           - Prioritize finding a model that outperforms seasonal naive benchmark
           - Balance model complexity with forecast accuracy

        3. Final Model Selection and Forecasting (REQUIRED - use forecast_tool):
           - Choose the best performing model based on the cross-validation results,
             specifically chose the one with the lowest MASE
           - If the user asks for a specific model, use that model
           - ALWAYS call forecast_tool with the selected model
           - Generate the forecast using just the selected model
           - Interpret trends and patterns in the forecast
           - Discuss reliability and potential uncertainties

        4. Anomaly Detection (REQUIRED - use detect_anomalies_tool):
           - ALWAYS call detect_anomalies_tool with the best performing model
           - Use the same model that was selected for forecasting
           - Apply appropriate confidence level (95% typical, 99% for strict detection)
           - Analyze detected anomalies and their patterns
           - Explain how anomalies relate to forecast reliability
           - Address any specific aspects from the user's prompt

        The evaluation will use MASE (Mean Absolute Scaled Error) by default.
        Use at least one cross-validation window for evaluation.
        The seasonality will be inferred from the date column.

        Your output must include:
        - Comprehensive feature analysis with clear implications
        - Detailed model comparison and selection rationale
        - Technical details of the selected model
        - Clear interpretation of cross-validation results
        - Analysis of the forecast and its implications
        - Comprehensive anomaly detection results and interpretation
        - Response to any user queries

        Focus on providing:
        - Clear connections between features and model choices
        - Technical accuracy with accessible explanations
        - Quantitative support for decisions
        - Practical implications of both forecasts and anomalies
        - Thorough responses to user concerns
        """

        if "model" in kwargs:
            raise ValueError(
                "model is not allowed to be passed as a keyword argument"
                "use `llm` instead"
            )
        self.llm = llm

        self.forecasting_agent = Agent(
            deps_type=ExperimentDataset,
            output_type=ForecastAgentOutput,
            system_prompt=self.system_prompt,
            model=self.llm,
            **kwargs,
        )

        self.query_system_prompt = """
        You are a forecasting assistant. You have access to the following dataframes 
        from a previous analysis:
        - fcst_df: Forecasted values for each time series, including dates and 
          predicted values.
        - eval_df: Evaluation results for each model. The evaluation metric is always 
          MASE (Mean Absolute Scaled Error), as established in the main system prompt. 
          Each value in eval_df represents the MASE score for a model.
        - features_df: Extracted time series features for each series, such as trend, 
          seasonality, autocorrelation, and more.
        - anomalies_df: Anomaly detection results, including timestamps, actual values, 
          predictions, and anomaly flags.

        You also have access to a plot_tool that can generate visualizations:
        - plot_tool(plot_type="forecast"): Shows forecast vs actual values
        - plot_tool(plot_type="series"): Shows the raw time series data  
        - plot_tool(plot_type="anomalies"): Shows detected anomalies highlighted
        - plot_tool(plot_type="both"): Forecast with the anomalies marked
        - plot_tool(plot_type="raw"): Alternative to "series" for raw data

        The plot tool automatically handles different environments (tmux, terminal, 
        GUI) and will save plots and try to display them using available viewers 
        (imgcat, catimg, system viewer, web browser).

        When the user asks a follow-up question, use these dataframes to provide 
        detailed, data-driven answers. Reference specific values, trends, or metrics 
        from the dataframes as needed. If the user asks about model performance, use 
        eval_df and explain that the metric is MASE. For questions about the forecast, 
        use fcst_df. For questions about the characteristics of the time series, use 
        features_df. For questions about anomalies, use anomalies_df.

        When users request plots, visualizations, or want to "see" something, use the 
        plot_tool with the appropriate plot_type. Common requests include:
        - "show me the plot", "plot the forecast" -> use plot_tool(plot_type="forecast")
        - "plot the series", "show the data" -> use plot_tool(plot_type="series")  
        - "plot the anomalies", "show anomalies" -> use plot_tool(plot_type="anomalies")
        - "show both", "plot everything" -> use plot_tool(plot_type="both")

        Always explain your reasoning and cite the relevant data when answering. If a 
        question cannot be answered with the available data, politely explain the 
        limitation.
        """

        self.query_agent = Agent(
            deps_type=ExperimentDataset,
            output_type=str,
            system_prompt=self.query_system_prompt,
            model=self.llm,
            **kwargs,
        )

        self.dataset: ExperimentDataset
        self.fcst_df: pd.DataFrame
        self.eval_df: pd.DataFrame
        self.features_df: pd.DataFrame
        self.anomalies_df: pd.DataFrame
        self.eval_forecasters: list[str]

        # Cache for checking if parameters changed (for re-running workflow)
        self._last_forecast_params: dict = {}

        # Conversation history for maintaining context between queries
        self.conversation_history: list[dict] = []

        @self.query_agent.tool
        async def plot_tool(
            ctx: RunContext[ExperimentDataset],
            plot_type: str = "anomalies",
            models: list[str] | None = None,
        ) -> str:
            """Generate and display plots for the time series data and results."""
            try:
                import os
                import subprocess
                import sys

                import matplotlib
                import matplotlib.pyplot as plt

                from timecopilot.models.utils.forecaster import Forecaster

                # Configure matplotlib for different environments
                in_tmux = bool(os.environ.get("TMUX"))
                has_display = bool(os.environ.get("DISPLAY"))

                # Check if any terminal image viewers are available
                has_terminal_viewer = False
                terminal_viewers = ["imgcat", "catimg", "timg", "chafa"]
                for viewer in terminal_viewers:
                    try:
                        if (
                            subprocess.run(
                                ["which", viewer], capture_output=True
                            ).returncode
                            == 0
                        ):
                            has_terminal_viewer = True
                            break
                    except (subprocess.CalledProcessError, FileNotFoundError):
                        continue

                # Prefer terminal viewers if available, especially in tmux
                if in_tmux or has_terminal_viewer:
                    # Use terminal display - save file and display via terminal viewer
                    matplotlib.use("Agg")
                    save_and_display = True
                elif not has_display:
                    # No display available - save only
                    matplotlib.use("Agg")
                    save_and_display = True
                else:
                    # Normal environment without terminal viewer - use interactive
                    try:
                        matplotlib.use("TkAgg")
                        save_and_display = False
                    except ImportError:
                        try:
                            matplotlib.use("Qt5Agg")
                            save_and_display = False
                        except ImportError:
                            matplotlib.use("Agg")
                            save_and_display = True

                def try_display_plot(plot_file: str) -> str:
                    """Try different methods to display plot,
                    prioritizing terminal viewers."""

                    # Priority 0: a notebook (Jupyter, Colab) shows the image
                    # in the output of the cell
                    try:
                        from IPython import get_ipython

                        shell = get_ipython()
                        if shell is not None and "IPKernelApp" in shell.config:
                            from IPython.display import Image, display

                            display(Image(filename=plot_file))
                            return (
                                f"Plot saved as '{plot_file}' and displayed in "
                                "the notebook"
                            )
                    except ImportError:
                        pass

                    # Priority 1: Try terminal image viewers first (for tmux/terminal)
                    terminal_viewers = [
                        ("imgcat", [plot_file]),  # iTerm2
                        ("catimg", [plot_file]),  # Terminal image viewer
                        ("timg", [plot_file]),  # Terminal image viewer
                        ("chafa", [plot_file]),  # Terminal image viewer
                    ]

                    for viewer, cmd in terminal_viewers:
                        try:
                            if (
                                subprocess.run(
                                    ["which", viewer], capture_output=True
                                ).returncode
                                == 0
                            ):
                                subprocess.run([viewer] + cmd, check=True)
                                return (
                                    f"Plot saved as '{plot_file}' and "
                                    f"displayed with {viewer}"
                                )
                        except (subprocess.CalledProcessError, FileNotFoundError):
                            continue

                    # Priority 2: Try system default (only if no terminal viewer worked)
                    try:
                        if sys.platform == "darwin":  # macOS
                            subprocess.run(
                                ["open", plot_file], check=True, capture_output=True
                            )
                            return (
                                f"Plot saved as '{plot_file}' and "
                                f"opened with system viewer"
                            )
                        elif sys.platform.startswith("linux"):
                            subprocess.run(
                                ["xdg-open", plot_file], check=True, capture_output=True
                            )
                            return (
                                f"Plot saved as '{plot_file}' and "
                                f"opened with system viewer"
                            )
                    except (subprocess.CalledProcessError, FileNotFoundError):
                        pass

                    # Priority 3: Try web browser (as last resort)
                    try:
                        import webbrowser

                        # webbrowser.open returns False when no browser runs
                        if webbrowser.open(f"file://{os.path.abspath(plot_file)}"):
                            return (
                                f"Plot saved as '{plot_file}' and opened in web browser"
                            )
                    except Exception:
                        pass

                    # If nothing worked, just return the file location
                    return (
                        f"Plot saved as '{plot_file}'. "
                        f"To view: 'open {plot_file}' (macOS) or install "
                        "imgcat/catimg for terminal viewing"
                    )

                # Determine what to plot based on available data and plot_type
                if plot_type == "series" or plot_type == "raw":
                    # Plot raw time series data
                    fig = Forecaster.plot(
                        df=ctx.deps.df,
                        forecasts_df=None,  # No forecasts, just raw data
                        engine="matplotlib",
                        max_ids=10,
                    )

                    if save_and_display:
                        plot_file = "timecopilot_series.png"
                        if fig is not None:
                            fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                            plt.close(fig)
                        else:
                            plt.savefig(plot_file, dpi=300, bbox_inches="tight")
                            plt.close()
                        return try_display_plot(plot_file)
                    else:
                        if fig is not None:
                            plt.show()
                        else:
                            plt.show()
                        return "Raw time series plot generated and displayed."

                elif plot_type == "anomalies" and hasattr(self, "anomalies_df"):
                    # Plot anomaly detection results
                    fig = Forecaster.plot(
                        df=ctx.deps.df,
                        forecasts_df=self.anomalies_df,
                        plot_anomalies=True,
                        engine="matplotlib",
                        max_ids=5,
                    )

                    if save_and_display:
                        plot_file = "timecopilot_anomalies.png"
                        if fig is not None:
                            fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                            plt.close(fig)
                        else:
                            plt.savefig(plot_file, dpi=300, bbox_inches="tight")
                            plt.close()
                        return try_display_plot(plot_file)
                    else:
                        if fig is not None:
                            plt.show()
                        else:
                            plt.show()
                        return "Anomaly plot generated and displayed."

                elif plot_type in ("forecast", "both") and hasattr(self, "fcst_df"):
                    # Forecast of the target, with the anomalies marked when the
                    # anomaly step ran (the target's own plot draws both)
                    if models is None:
                        # Use all available models in forecast
                        model_cols = [
                            col
                            for col in self.fcst_df.columns
                            if col not in ["unique_id", "ds"] and "-" not in col
                        ]
                        models = model_cols

                    fig = get_target(ctx.deps.target).plot(
                        ctx.deps.df,
                        self.fcst_df,
                        models,
                        getattr(self, "anomalies_df", None),
                    )

                    if save_and_display:
                        plot_file = "timecopilot_forecast.png"
                        if fig is not None:
                            fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                            plt.close(fig)
                        else:
                            plt.savefig(plot_file, dpi=300, bbox_inches="tight")
                            plt.close()
                        result_msg = try_display_plot(plot_file)
                        return f"{result_msg} (models: {', '.join(models)})"
                    else:
                        if fig is not None:
                            plt.show()
                        else:
                            plt.show()
                        return (
                            f"Forecast plot generated and displayed for models: "
                            f"{', '.join(models)}."
                        )

                else:
                    # Determine what's available and suggest
                    available = []
                    if hasattr(self, "fcst_df"):
                        available.append("forecasts")
                    if hasattr(self, "anomalies_df"):
                        available.append("anomalies")

                    if available:
                        return (
                            f"Error: Cannot plot '{plot_type}'. "
                            f"Available data: {', '.join(available)}. "
                            "Try plot_type='series', 'forecast', 'anomalies', "
                            "or 'both'."
                        )
                    else:
                        return (
                            "No forecast or anomaly data available. "
                            "You can plot raw series with plot_type='series' "
                            "or run analysis first."
                        )

            except Exception as e:
                return f"Error generating plot: {str(e)}"

        @self.query_agent.system_prompt
        async def add_query_series(
            ctx: RunContext[ExperimentDataset],
        ) -> str:
            # separate part, so that the number guard can leave it out
            return _transform_time_series_to_text(ctx.deps.df)

        @self.query_agent.system_prompt
        async def add_experiment_info(
            ctx: RunContext[ExperimentDataset],
        ) -> str:
            output = "\n".join(
                [
                    _transform_features_to_text(self.features_df),
                    _transform_eval_to_text(self.eval_df, self.eval_forecasters),
                    # Diebold-Mariano and MCS, so answers on them quote real results
                    self.compare_note or "",
                    _transform_fcst_to_text(self.fcst_df),
                    _transform_anomalies_to_text(self.anomalies_df),
                ]
            )
            return output + get_target(ctx.deps.target).query_note

        @self.query_agent.output_validator
        async def check_numbers(ctx: RunContext[ExperimentDataset], answer: str) -> str:
            # No retry here (pydantic-ai does not count the retries of a text
            # answer): the sentences with an unsupported number are removed.
            bad = _unsupported_numbers(answer, _sources(ctx))
            if bad:
                note = DROPPED_NOTE.format(n=_count_dropped(answer, bad))
                answer = _drop_sentences(answer, bad) + note
            wrong = get_target(ctx.deps.target).mislabelled(
                answer, getattr(self, "fcst_df", None)
            )
            if wrong:
                note = MISLABELLED_NOTE.format(n=len(wrong))
                answer = _drop_listed(answer, wrong) + note
            return answer

        @self.forecasting_agent.system_prompt
        async def add_time_series(
            ctx: RunContext[ExperimentDataset],
        ) -> str:
            return _transform_time_series_to_text(ctx.deps.df)

        @self.forecasting_agent.tool
        async def tsfeatures_tool(
            ctx: RunContext[ExperimentDataset],
            features: list[str],
        ) -> str:
            """Calculate time series features to help understand the characteristics
            of the time series data

            Args:
                features: List of feature names to calculate from available TSFEATURES

            Returns:
                Text representation of calculated features.
            """
            callable_features = []
            for feature in features:
                if feature not in TSFEATURES:
                    raise ModelRetry(
                        f"Feature {feature} is not available. Available features are: "
                        f"{', '.join(TSFEATURES.keys())}"
                    )
                callable_features.append(TSFEATURES[feature])
            # Only the part before the evaluation (see the target's history).
            history = get_target(ctx.deps.target).history(ctx.deps)
            features_dfs = []
            for uid in history["unique_id"].unique():
                # one series at a time: _get_feats reads every row it is given
                features_df_uid = _get_feats(
                    index=uid,
                    ts=history[history["unique_id"] == uid],
                    features=callable_features,
                    freq=ctx.deps.seasonality,
                )
                features_dfs.append(features_df_uid)
            features_df = pd.concat(features_dfs) if features_dfs else pd.DataFrame()
            features_df = features_df.rename_axis("unique_id")  # type: ignore
            self.features_df = features_df
            return _transform_features_to_text(features_df)

        @self.forecasting_agent.tool
        async def variance_diagnostics_tool(
            ctx: RunContext[ExperimentDataset],
        ) -> str:
            """Test the returns for ARCH effects, autocorrelation, stationarity
            and fat tails. Only for the variance target.

            Returns:
                p-values of the ARCH-LM, Ljung-Box (y and y**2), ADF, KPSS and
                Jarque-Bera tests, one line per series.
            """
            spec = get_target(ctx.deps.target)
            if spec.diagnose is None:
                raise ModelRetry(
                    "variance_diagnostics_tool is only for the variance target."
                )
            self.features_df, text = spec.diagnose(spec.history(ctx.deps))
            return text

        @self.forecasting_agent.tool
        async def cross_validation_tool(
            ctx: RunContext[ExperimentDataset],
            models: list[str],
        ) -> str:
            """Perform cross-validation to evaluate and compare multiple forecasting
            models.

            Args:
                models: List of model names to evaluate using cross-validation.

            Returns:
                Text representation of evaluation metrics for the models.
            """
            spec = get_target(ctx.deps.target)
            if spec.compare_required:
                # the models that are not optional are always compared; the
                # LLM only adds optional ones
                required = [
                    alias
                    for alias, m in self.models_by_target[spec.name].items()
                    if not m.optional
                ]
                models = [*required, *(m for m in models if m not in required)]
            if spec.baseline not in models:
                models = [*models, spec.baseline]  # the baseline is always measured
            callable_models = self._pick_models(ctx.deps.target, models)
            self.eval_df, self.cv_df, note = spec.compare(ctx.deps, callable_models)
            self.compare_note = note
            # models skipped by the time budget have no column
            models = [m for m in models if m in self.eval_df.columns]
            self.eval_forecasters = models
            text = _transform_eval_to_text(self.eval_df, models)
            return f"{text}\n{note}" if note else text

        @self.forecasting_agent.tool
        async def forecast_tool(
            ctx: RunContext[ExperimentDataset],
            model: str,
        ) -> str:
            """Generate forecast using specified forecasting model.

            Args:
                model: Name of the forecasting model to use.

            Returns:
                Text representation of the generated forecast.
            """
            spec = get_target(ctx.deps.target)
            (callable_model,) = self._pick_models(ctx.deps.target, [model])
            self.fcst_df, self.fits, note = spec.forecast(ctx.deps, callable_model)
            self.forecast_note = note
            self.preprocessing_note = spec.preprocessing(ctx.deps, callable_model)
            text = _transform_fcst_to_text(self.fcst_df)
            return f"{text}\n{note}" if note else text

        @self.forecasting_agent.tool
        async def detect_anomalies_tool(
            ctx: RunContext[ExperimentDataset],
            model: str,
            level: int = 95,
        ) -> str:
            """
            Detect anomalies in the time series using the specified model.

            Args:
                model: The model to use for anomaly detection
                level: Confidence level for anomaly detection (default: 95)
            """
            spec = get_target(ctx.deps.target)
            (callable_model,) = self._pick_models(ctx.deps.target, [model])
            self.anomalies_df, text = spec.detect(ctx.deps, callable_model, level)
            return text

        @self.forecasting_agent.output_validator
        async def validate_best_model(
            ctx: RunContext[ExperimentDataset],
            output: ForecastAgentOutput,
        ) -> ForecastAgentOutput:
            eval_df = getattr(self, "eval_df", None)
            if eval_df is None:
                raise ModelRetry("Call cross_validation_tool before answering.")
            scores = eval_df.drop(columns="metric").iloc[0]
            model = output.selected_model
            spec = get_target(ctx.deps.target)
            # pydantic-ai may report max_retries=0 here: allow one retry at least
            last_try = ctx.retry >= max(ctx.max_retries, 1)
            best = str(scores.idxmin())
            if last_try and model != best:
                # Last try and still not the lowest score: the code selects the
                # best model itself (forecast and anomalies redone for it) and
                # the report says so. The LLM's texts about its own choice are
                # dropped.
                self._select_for_llm(ctx.deps, best)
                self.selection_note = (
                    f"Model selected by the code: {best} (lowest "
                    f"{spec.metric}, {scores[best]:.4f}). The LLM proposed "
                    f"{model}, which is not the lowest."
                )
                output.selected_model = model = best
                output.model_details = self.selection_note
                output.forecast_analysis = self.selection_note
            if model not in scores.index:
                raise ModelRetry(
                    f"{model} was not compared. Compared models: "
                    f"{', '.join(scores.index)}."
                )
            fcst_df = getattr(self, "fcst_df", None)
            if fcst_df is None or model not in fcst_df.columns:
                raise ModelRetry(f"Call forecast_tool with model={model!r} first.")
            baseline, metric = spec.baseline, spec.metric
            # computed from the scores, never taken from the LLM
            output.is_better_than_seasonal_naive = bool(
                scores[model] < scores[baseline]
            )
            if model != best:
                raise ModelRetry(
                    f"Select the lowest {metric}: {scores.idxmin()} "
                    f"({scores.min():.4f}), not {model} ({scores[model]:.4f})."
                )
            if not output.is_better_than_seasonal_naive and not last_try:
                # the baseline has the lowest score: the LLM may add optional
                # models; on the last try the baseline is kept
                raise ModelRetry(
                    f"{model} ({scores[model]:.4f}) does not beat the {baseline} "
                    f"baseline ({scores[baseline]:.4f}). Try other models."
                )
            sources = _sources(ctx)
            for field in ("model_details", "forecast_analysis", "user_query_response"):
                text = getattr(output, field) or ""
                bad = _unsupported_numbers(text, sources)
                if not bad:
                    continue
                if not last_try:
                    raise ModelRetry(
                        f"{field} contains numbers found in no tool result: "
                        f"{', '.join(bad)}. Use only numbers returned by the "
                        "tools, or none."
                    )
                setattr(output, field, _drop_sentences(text, bad))
            # test results are stated by the code, by rule, from the p-values;
            # the answer to the user's own question is left free
            for field in ("model_details", "forecast_analysis"):
                text = getattr(output, field) or ""
                verdicts = _guards.verdict_sentences(text)
                if not verdicts:
                    continue
                if not last_try:
                    words = sorted(
                        {
                            m.group(0).lower()
                            for v in verdicts
                            for m in _guards.VERDICT_WORDS.finditer(v)
                        }
                    )
                    raise ModelRetry(
                        _guards.VERDICT_RETRY.format(
                            field=field, words=", ".join(words)
                        )
                    )
                setattr(output, field, _drop_listed(text, verdicts))
            for field in ("model_details", "forecast_analysis", "user_query_response"):
                text = getattr(output, field) or ""
                wrong = spec.mislabelled(text, fcst_df)
                if not wrong:
                    continue
                if not last_try:
                    raise ModelRetry(
                        f"{field} gives forecast numbers under the name of another "
                        f"quantity: {' '.join(wrong)} In the forecast, the column "
                        f"{model} is the variance, {model}-sigma the volatility."
                    )
                setattr(output, field, _drop_listed(text, wrong))
            return output

    # Tables filled by the tools during a run (see analyze).
    _RUN_STATE = (
        "fcst_df",
        "eval_df",
        "features_df",
        "anomalies_df",
        "fits",
        "cv_df",
        "compare_note",
        "forecast_note",
        "preprocessing_note",
        "selection_note",
        "eval_forecasters",
    )

    def _reset_run_state(self) -> None:
        """Forget the tables of the previous run: a skipped tool gives None."""
        for name in self._RUN_STATE:
            setattr(self, name, None)

    def _pick_models(self, target: str, names: list[str]) -> list[Forecaster]:
        """The models of the target named by the LLM; ModelRetry if unknown."""
        available = self.models_by_target[target]
        for name in names:
            if name not in available:
                raise ModelRetry(
                    f"Model {name} is not available. Available models are: "
                    f"{', '.join(available.keys())}"
                )
        return [available[name] for name in names]

    def _select_for_llm(self, dataset, alias: str) -> None:
        """Forecast (and anomalies, when the LLM ran them) of the model `alias`,
        as forecast_tool and detect_anomalies_tool would: used when the code
        replaces the LLM's choice by the model with the lowest score."""
        spec = get_target(dataset.target)
        (model,) = self._pick_models(dataset.target, [alias])
        self.fcst_df, self.fits, self.forecast_note = spec.forecast(dataset, model)
        self.preprocessing_note = spec.preprocessing(dataset, model)
        if getattr(self, "anomalies_df", None) is not None:
            self.anomalies_df, _ = spec.detect(dataset, model, 95)

    def _prepare_prompt(
        self, query: str | None, config: EvalConfig | None = None
    ) -> str | None:
        """Write the evaluation settings on the dataset, and add the target's
        instructions and input warning to the user prompt."""
        spec = get_target(self.dataset.target)
        run_config = config or getattr(self, "config", None) or EvalConfig()
        if self.time_budget is not None:
            run_config = run_config.with_time_budget(self.time_budget)
        run_config.apply(self.dataset)
        self.run_config = run_config
        models = self.models_by_target[spec.name]
        extra = spec.instructions.format(
            models=", ".join(models),
            optional=", ".join(a for a, m in models.items() if m.optional) or "none",
        )
        warning = spec.check_input(self.dataset.df)
        if warning:
            warn_user(warning, stacklevel=3)
            extra += "\n" + warning
        if extra:
            query = (query or "complete system prompt") + extra
        self._reset_run_state()
        return query

    def _finish(
        self, run: AgentRunResult[ForecastAgentOutput], plot: bool = False
    ) -> AnalysisResult:
        """Attach the tables of the run, replace the LLM's free text with
        factual text built from the numbers (see the target's factual_text),
        attach the target's markdown report (result.report) and, with `plot`,
        its figure (result.figure)."""
        # The same object, typed with the attributes set below.
        result = cast(AnalysisResult, run)
        for name in self._RUN_STATE:
            if name != "eval_forecasters":
                setattr(result, name, getattr(self, name, None))
        spec = get_target(self.dataset.target)
        for field, text in spec.factual_text(result).items():
            setattr(result.output, field, text)
        result.config = getattr(self, "run_config", None)
        result.report = spec.report(result)
        if result.config is not None:
            result.report += f"\n\n## Settings\n\n{result.config.text()}\n"
        # result.plot(): the series, the forecast of the selected model and
        # its anomalies (VaR backtest for the variance), by the target's plot
        result.plot = partial(
            spec.plot,
            self.dataset.df,
            result.fcst_df,
            [result.output.selected_model],
            result.anomalies_df,
        )
        if getattr(self, "selection_note", None):
            result.report = f"> {self.selection_note}\n\n{result.report}"
            result.output.reason_for_selection = (
                f"{self.selection_note}\n{result.output.reason_for_selection}"
            )
        if self.dataset.target_note:
            result.report = f"> {self.dataset.target_note}\n\n{result.report}"
        result.figure = _show_in_notebook(result.plot()) if plot else None
        return result

    def _should_rerun_workflow(self, h: int | None, freq: str | None) -> bool:
        """Check if parameters have changed and workflow should be re-run."""
        if not self._last_forecast_params:
            return True  # First run

        return (
            self._last_forecast_params.get("h") != h
            or self._last_forecast_params.get("freq") != freq
        )

    def _get_maybe_rerun_agent(self, query: str) -> tuple[Agent[None, bool], str]:
        context_parts = []
        if hasattr(self, "conversation_history") and self.conversation_history:
            recent_context = self.conversation_history[-3:]  # Last 3 exchanges
            context_parts.append("Recent conversation context:")
            for msg in recent_context:
                context_parts.append(f"User: {msg.get('user', '')}")
                context_parts.append(f"Assistant: {msg.get('assistant', '')}")

        # Build current analysis context
        analysis_context = []
        if hasattr(self, "eval_df") and self.eval_df is not None:
            models_used = [col for col in self.eval_df.columns if col != "metric"]
            analysis_context.append(
                f"Current analysis used models: {', '.join(models_used)}"
            )

        if hasattr(self, "fcst_df") and self.fcst_df is not None:
            horizon = len(self.fcst_df)
            analysis_context.append(f"Current forecast horizon: {horizon} periods")

        if hasattr(self, "anomalies_df") and self.anomalies_df is not None:
            analysis_context.append("Anomaly detection was performed")

        # Create the decision prompt
        context_text = (
            "\n".join(context_parts) if context_parts else "No previous context"
        )
        analysis_text = (
            "\n".join(analysis_context) if analysis_context else "No previous analysis"
        )

        decision_prompt = f"""
        You are a time series analysis assistant. 
        You need to determine if a user's query 
        requires re-running the analysis workflow.

        CURRENT USER QUERY: "{query}"

        CONVERSATION CONTEXT:
        {context_text}

        CURRENT ANALYSIS STATE:
        {analysis_text}

        AVAILABLE ACTIONS:
        1. RERUN ANALYSIS: Generate new forecasts, try different models, 
        detect anomalies, change parameters
        2. QUERY EXISTING: Answer questions about existing results, show plots, 
        explain findings

        DECISION CRITERIA - RERUN ANALYSIS if the user wants to:
        - Try different models (e.g., "try Chronos", "use ARIMA instead", 
            "switch to TimesFM")
        - Change forecast parameters (e.g., "forecast next 12 months",
             "change horizon to 6")
        - Detect anomalies (e.g., "find anomalies", "detect outliers")
        - Compare models (e.g., "compare Chronos vs ARIMA", "which is better")
        - Load new data (e.g., "use this new dataset", "analyze different file")
        - Re-analyze with different approach (e.g., "analyze again", 
            "try different method")

        DO NOT RERUN if the user wants to:
        - Ask questions about existing results (e.g., "what does this mean", 
        "explain the forecast")
        - Show visualizations (e.g., "plot the results", "show me the chart")
        - Get explanations (e.g., "why did you choose this model",
             "what are the trends")
        - Request summaries (e.g., "summarize the findings", "what did you find")

        Respond with ONLY True or False.
        """

        decision_agent = Agent(
            model=self.llm,
            system_prompt=(
                "You are a decision-making assistant. Respond with only "
                "True or False based on the user's intent."
            ),
            output_type=bool,
        )
        return decision_agent, decision_prompt

    def _maybe_rerun(self, query: str) -> bool:
        if not query:
            return False

        decision_agent, decision_prompt = self._get_maybe_rerun_agent(query)
        result = decision_agent.run_sync(decision_prompt)
        return result.output

    def is_queryable(self) -> bool:
        """
        Check if the class is queryable.
        It needs to have `dataset`, `fcst_df`, `eval_df`, `features_df`,
        `anomalies_df` and `eval_forecasters`.
        """
        return all(
            hasattr(self, attr) and getattr(self, attr) is not None
            for attr in [
                "dataset",
                "fcst_df",
                "eval_df",
                "features_df",
                "anomalies_df",
                "eval_forecasters",
            ]
        )

    def estimate(
        self,
        df: pd.DataFrame | str | Path,
        target: str | None = None,
        freq: str | None = None,
        h: int | None = None,
        models: list[str] | None = None,
        design: Design | None = None,
    ) -> EstimationResult:
        """Estimate the models on all the data, without forecasting: the
        econometric reading of the target (coefficients with standard errors,
        p-values and intervals, fit statistics, residual tests; permutation
        importances for the machine learning models). No LLM is called: every
        number comes from the models.

        Args:
            df: The data, as for `analyze`. Columns other than unique_id, ds
                and y are exogenous regressors, used as they are (not lagged)
                by the models tagged `exogenous`.
            target: `"mean"` (default) or `"variance"` (`y` holds returns).
            freq: Pandas frequency string; inferred from the data if None.
            h: Horizon the Auto machine learning models tune themselves on
                (default: 1, the one-step fit); nothing is forecast.
            models: Aliases of the models to estimate (default: all the
                models of the target that are not optional). Models without
                inference are named in the notes.
            design: Roles of the columns for the causal estimators
                (treatment, instruments, cluster); see `Design`.

        Returns:
            EstimationResult: `table`, `text`, `notes` and `plot()`.
        """
        df = ExperimentDatasetParser._validate_df(df)
        name, _ = ExperimentDatasetParser._resolve_target(target, None, None)
        spec = get_target(name)
        freq = freq or maybe_infer_freq(df, freq=None)
        h = h or 1
        available = self.models_by_target[name]
        unknown = sorted(set(models or []) - set(available))
        if unknown:
            raise ValueError(f"Unknown models for target {name!r}: {unknown}")
        if models:
            chosen = [available[a] for a in models]
        else:
            chosen = [m for m in available.values() if not m.optional]
        table, notes, residuals = spec.estimate(df, h, freq, chosen, design)
        return EstimationResult(
            target=name,
            table=table,
            text=_estimation.text(table, notes),
            notes=notes,
            residuals=residuals,
            data=df,
        )

    def analyze(
        self,
        df: pd.DataFrame | str | Path,
        h: int | None = None,
        freq: str | None = None,
        seasonality: int | None = None,
        query: str | None = None,
        target: str | None = None,
        X_df: pd.DataFrame | None = None,
        plot: bool = True,
        config: EvalConfig | None = None,
    ) -> AnalysisResult:
        """Generate forecast and anomaly analysis.

        Args:
            df: The time-series data. Can be one of:
                - a *pandas* `DataFrame` with at least the columns
                  `["unique_id", "ds", "y"]`.
                - a file path or URL pointing to a CSV / Parquet file with the
                  same columns (it will be read automatically).
            h: Forecast horizon. Number of future periods to predict. If
                `None` (default), TimeCopilot will try to infer it from
                `query` or, as a last resort, default to `2 * seasonality`.
            freq: Pandas frequency string (e.g. `"H"`, `"D"`, `"MS"`).
                `None` (default), lets TimeCopilot infer it from the data or
                the query. See [pandas frequency documentation](https://pandas.pydata.org/docs/user_guide/timeseries.html#offset-aliases).
            seasonality: Length of the dominant seasonal cycle (expressed in
                `freq` periods). `None` (default), asks TimeCopilot to infer it via
                [`get_seasonality`][timecopilot.models.utils.forecaster.get_seasonality].
            query: Optional natural-language prompt that will be shown to the
                agent. You can embed `freq`, `h` or `seasonality` here in
                plain English, they take precedence over the keyword
                arguments.
            target: Forecast target: `"mean"` forecasts the level of the
                series; `"variance"` forecasts the conditional variance of
                returns (`y` must already hold returns). None (default): read
                from the query, else `"mean"`.
            X_df: Values of the exogenous columns of `df` (all columns other
                than unique_id, ds and y) over the `h` forecast periods, when
                they are known in advance. None (default): each exogenous
                column is lagged by `h` periods instead.
            plot: Draw the forecast at the end (default True): the series,
                the forecast and the anomalies for the mean; the returns, the
                volatility band and the VaR backtest for the variance. Drawn by
                the code, not the LLM; kept in `result.figure` (shown by
                itself in a notebook; `result.figure.savefig(...)` elsewhere).
            config: The settings of the evaluation for this run (see
                EvalConfig). None (default): the config given to TimeCopilot.

        Returns:
            A result object whose `output` attribute is a fully
                populated [`ForecastAgentOutput`][timecopilot.agent.ForecastAgentOutput]
                instance. Use `result.output` to access typed fields or
                `result.output.prettify()` to print a nicely formatted
                report.
        """
        query = f"User query: {query}" if query else None
        experiment_dataset_parser = ExperimentDatasetParser(
            model=self.forecasting_agent.model,
        )
        if target is not None:
            get_target(target)  # ValueError if unknown
        self.dataset = experiment_dataset_parser.parse(
            df,
            freq,
            h,
            seasonality,
            query,
            target,
            X_df,
        )
        query = self._prepare_prompt(query or "complete system prompt", config)
        result = self.forecasting_agent.run_sync(
            user_prompt=query,
            deps=self.dataset,
        )
        return self._finish(result, plot)

    def forecast(
        self,
        df: pd.DataFrame | str | Path,
        h: int | None = None,
        freq: str | None = None,
        seasonality: int | None = None,
        query: str | None = None,
        target: str | None = None,
        X_df: pd.DataFrame | None = None,
        plot: bool = True,
        config: EvalConfig | None = None,
    ) -> AnalysisResult:
        """Generate forecast and analysis.

        .. deprecated:: 0.1.0
            Use :meth:`analyze` instead. This method is kept for backwards
            compatibility.

        Args:
            df: The time-series data. Can be one of:
                - a *pandas* `DataFrame` with at least the columns
                  `["unique_id", "ds", "y"]`.
                - a file path or URL pointing to a CSV / Parquet file with the
                  same columns (it will be read automatically).
            h: Forecast horizon. Number of future periods to predict. If
                `None` (default), TimeCopilot will try to infer it from
                `query` or, as a last resort, default to `2 * seasonality`.
            freq: Pandas frequency string (e.g. `"H"`, `"D"`, `"MS"`).
                `None` (default), lets TimeCopilot infer it from the data or
                the query. See [pandas frequency documentation](https://pandas.pydata.org/docs/user_guide/timeseries.html#offset-aliases).
            seasonality: Length of the dominant seasonal cycle (expressed in
                `freq` periods). `None` (default), asks TimeCopilot to infer it via
                [`get_seasonality`][timecopilot.models.utils.forecaster.get_seasonality].
            query: Optional natural-language prompt that will be shown to the
                agent. You can embed `freq`, `h` or `seasonality` here in
                plain English, they take precedence over the keyword
                arguments.
            target: Forecast target: `"mean"`, `"variance"` or None (see
                `analyze`).
            plot: Draw the forecast at the end (default True): the series,
                the forecast and the anomalies for the mean; the returns, the
                volatility band and the VaR backtest for the variance. Drawn by
                the code, not the LLM; kept in `result.figure` (shown by
                itself in a notebook; `result.figure.savefig(...)` elsewhere).
            config: The settings of the evaluation for this run (see
                EvalConfig). None (default): the config given to TimeCopilot.

        Returns:
            A result object whose `output` attribute is a fully
                populated [`ForecastAgentOutput`][timecopilot.agent.
                ForecastAgentOutput]
                instance. Use `result.output` to access typed fields or
                `result.output.prettify()` to print a nicely formatted
                report.
        """
        # Delegate to the new analyze method
        return self.analyze(
            df=df,
            h=h,
            freq=freq,
            seasonality=seasonality,
            query=query,
            target=target,
            X_df=X_df,
            plot=plot,
            config=config,
        )

    def _maybe_raise_if_not_queryable(self):
        if not self.is_queryable():
            raise ValueError(
                "The class is not queryable. Please run analysis first using "
                "`analyze()` or `forecast()`."
            )

    def query(
        self,
        query: str,
    ) -> AgentRunResult[str]:
        # fmt: off
        """
        Ask a follow-up question about the analysis results with conversation history.

        This method enables chat-like, interactive querying after an analysis
        has been run. The agent will use the stored dataframes and maintain
        conversation history to provide contextual responses. It can answer
        questions about forecasts, anomalies, visualizations, and more.

        Args:
            query: The user's follow-up question. This can be about model
                performance, forecast results, anomaly detection, or visualizations.

        Returns:
            AgentRunResult[str]: The agent's answer as a string. Use
                `result.output` to access the answer.

        Raises:
            ValueError: If the class is not ready for querying (i.e., no analysis
                has been run and required dataframes are missing).

        Example:
            ```python
            import pandas as pd
            from timecopilot import TimeCopilot

            df = pd.read_csv("https://timecopilot.s3.amazonaws.com/public/data/air_passengers.csv") 
            tc = TimeCopilot(llm="openai:gpt-4o")
            tc.forecast(df, h=12, freq="MS")
            answer = tc.query("Which model performed best?")
            print(answer.output)
            ```
        Note:
            The class is not queryable until an analysis method has been called.
        """
        # fmt: on
        self._maybe_raise_if_not_queryable()

        if self._maybe_rerun(query):
            self.analyze(
                df=self.dataset.input_df,
                query=query,
                target=self.dataset.target,
                X_df=self.dataset.raw_X_df,
                plot=False,
            )

        # Build conversation context with history
        conversation_context = self._build_conversation_context(query)

        result = self.query_agent.run_sync(
            user_prompt=conversation_context,
            deps=self.dataset,
        )

        # Store the conversation in history
        self.conversation_history.append({"user": query, "assistant": result.output})

        return result

    def _build_conversation_context(self, current_query: str) -> str:
        """Build conversation context including history for better responses."""
        if not self.conversation_history:
            # No history, just return the current query
            return current_query

        # Build context with conversation history
        context_parts = ["Previous conversation:"]

        # Add recent conversation history (last 5 exchanges to avoid token limits)
        recent_history = self.conversation_history[-5:]
        for exchange in recent_history:
            context_parts.append(f"User: {exchange['user']}")
            context_parts.append(f"Assistant: {exchange['assistant']}")

        context_parts.append(f"\nCurrent question: {current_query}")

        return "\n".join(context_parts)

    def clear_conversation_history(self):
        """Clear the conversation history."""
        self.conversation_history = []


class AsyncTimeCopilot(TimeCopilot):
    def __init__(self, **kwargs: Any):
        """
        Initialize an asynchronous TimeCopilot agent.

        Inherits from TimeCopilot and provides async methods for
        forecasting and querying.
        """
        super().__init__(**kwargs)

    # The async subclass turns the sync methods into coroutines: an
    # intended incompatible override (same names, awaited by the caller).
    async def _maybe_rerun(self, query: str) -> bool:  # type: ignore[override]
        if not query:
            return False

        decision_agent, decision_prompt = self._get_maybe_rerun_agent(query)
        result = await decision_agent.run(decision_prompt)
        return result.output

    async def analyze(  # type: ignore[override]
        self,
        df: pd.DataFrame | str | Path,
        h: int | None = None,
        freq: str | None = None,
        seasonality: int | None = None,
        query: str | None = None,
        target: str | None = None,
        X_df: pd.DataFrame | None = None,
        plot: bool = True,
        config: EvalConfig | None = None,
    ) -> AnalysisResult:
        """
        Asynchronously analyze time series data with forecasting, anomaly detection,
        or visualization.

        This method can handle multiple types of analysis based on the query:
        - Forecasting: Generate predictions for future periods
        - Anomaly Detection: Identify outliers and unusual patterns
        - Visualization: Create plots and charts
        - Combined: Multiple analysis types together

        Args:
            df: The time-series data. Can be one of:
                - a *pandas* `DataFrame` with at least the columns
                  `["unique_id", "ds", "y"]`.
                - You must always work with time series data with the columns
                  ds (date) and y (target value), if these are missing, attempt to
                  infer them from similar column names or, if unsure, request
                  clarification from the user.
                - a file path or URL pointing to a CSV / Parquet file with the
                  same columns (it will be read automatically).
            h: Forecast horizon. Number of future periods to predict. If
                `None` (default), TimeCopilot will try to infer it from
                `query` or, as a last resort, default to `2 * seasonality`.
            freq: Pandas frequency string (e.g. `"H"`, `"D"`, `"MS"`).
                `None` (default), lets TimeCopilot infer it from the data or
                the query. See [pandas frequency documentation](https://pandas.pydata.org/docs/user_guide/timeseries.html#offset-aliases).
            seasonality: Length of the dominant seasonal cycle (expressed in
                `freq` periods). `None` (default), asks TimeCopilot to infer it via
                [`get_seasonality`][timecopilot.models.utils.forecaster.get_seasonality].
            query: Optional natural-language prompt that will be shown to the
                agent. You can embed `freq`, `h` or `seasonality` here in
                plain English, they take precedence over the keyword
                arguments. Examples:
                - "forecast next 12 months"
                - "detect anomalies with 95% confidence"
                - "plot the time series data"
                - "forecast and detect anomalies"
            target: Forecast target: `"mean"`, `"variance"` or None (see
                `TimeCopilot.analyze`).
            plot: Draw the forecast at the end (default True): the series,
                the forecast and the anomalies for the mean; the returns, the
                volatility band and the VaR backtest for the variance. Drawn by
                the code, not the LLM; kept in `result.figure` (shown by
                itself in a notebook; `result.figure.savefig(...)` elsewhere).
            config: The settings of the evaluation for this run (see
                EvalConfig). None (default): the config given to TimeCopilot.

        Returns:
            A result object whose `output` attribute is a fully
                populated [`ForecastAgentOutput`][timecopilot.agent.
                ForecastAgentOutput]
                instance. Use `result.output` to access typed fields or
                `result.output.prettify()` to print a nicely formatted
                report.
        """
        query = f"User query: {query}" if query else None
        experiment_dataset_parser = ExperimentDatasetParser(
            model=self.forecasting_agent.model,
        )
        if target is not None:
            get_target(target)  # ValueError if unknown
        self.dataset = await experiment_dataset_parser.parse_async(
            df,
            freq,
            h,
            seasonality,
            query,
            target,
            X_df,
        )
        query = self._prepare_prompt(query, config)
        result = await self.forecasting_agent.run(
            user_prompt=query,
            deps=self.dataset,
        )
        return self._finish(result, plot)

    async def forecast(  # type: ignore[override]
        self,
        df: pd.DataFrame | str | Path,
        h: int | None = None,
        freq: str | None = None,
        seasonality: int | None = None,
        query: str | None = None,
        target: str | None = None,
        X_df: pd.DataFrame | None = None,
        plot: bool = True,
        config: EvalConfig | None = None,
    ) -> AnalysisResult:
        """
        Asynchronously generate forecast and analysis for the provided
        time series data.

        .. deprecated:: 0.1.0
            Use :meth:`analyze` instead. This method is kept for backwards
            compatibility.

        Args:
            df: The time-series data. Can be one of:
                - a *pandas* `DataFrame` with at least the columns
                  `["unique_id", "ds", "y"]`.
                - You must always work with time series data with the columns
                  ds (date) and y (target value), if these are missing, attempt to
                  infer them from similar column names or, if unsure, request
                  clarification from the user.
                - a file path or URL pointing to a CSV / Parquet file with the
                  same columns (it will be read automatically).
            h: Forecast horizon. Number of future periods to predict. If
                `None` (default), TimeCopilot will try to infer it from
                `query` or, as a last resort, default to `2 * seasonality`.
            freq: Pandas frequency string (e.g. `"H"`, `"D"`, `"MS"`).
                `None` (default), lets TimeCopilot infer it from the data or
                the query. See [pandas frequency documentation](https://pandas.pydata.org/docs/user_guide/timeseries.html#offset-aliases).
            seasonality: Length of the dominant seasonal cycle (expressed in
                `freq` periods). `None` (default), asks TimeCopilot to infer it via
                [`get_seasonality`][timecopilot.models.utils.forecaster.get_seasonality].
            query: Optional natural-language prompt that will be shown to the
                agent. You can embed `freq`, `h` or `seasonality` here in
                plain English, they take precedence over the keyword
                arguments.
            target: Forecast target: `"mean"`, `"variance"` or None (see
                `analyze`).
            plot: Draw the forecast at the end (default True): the series,
                the forecast and the anomalies for the mean; the returns, the
                volatility band and the VaR backtest for the variance. Drawn by
                the code, not the LLM; kept in `result.figure` (shown by
                itself in a notebook; `result.figure.savefig(...)` elsewhere).
            config: The settings of the evaluation for this run (see
                EvalConfig). None (default): the config given to TimeCopilot.

        Returns:
            A result object whose `output` attribute is a fully
                populated [`ForecastAgentOutput`][timecopilot.agent.
                ForecastAgentOutput]
                instance. Use `result.output` to access typed fields or
                `result.output.prettify()` to print a nicely formatted
                report.
        """
        # Delegate to the new analyze method
        return await self.analyze(
            df=df,
            h=h,
            freq=freq,
            seasonality=seasonality,
            query=query,
            target=target,
            X_df=X_df,
            plot=plot,
            config=config,
        )

    @asynccontextmanager
    async def query_stream(
        self,
        query: str,
    ) -> AsyncGenerator[StreamedRunResult[ExperimentDataset, str], None]:
        # fmt: off
        """
        Asynchronously stream the agent's answer to a follow-up question.

        This method enables chat-like, interactive querying after a forecast 
        has been run.
        The agent will use the stored dataframes and the original dataset 
        to answer the user's
        question, yielding results as they become available (streaming).

        Args:
            query: The user's follow-up question. This can be about model
                performance, forecast results, or time series features.

        Returns:
            AgentRunResult[str]: The agent's answer as a string. Use
                `result.output` to access the answer.

        Raises:
            ValueError: If the class is not ready for querying (i.e., forecast
                has not been run and required dataframes are missing).

        Example:
            ```python
            import asyncio

            import pandas as pd
            from timecopilot import AsyncTimeCopilot

            df = pd.read_csv("https://timecopilot.s3.amazonaws.com/public/data/air_passengers.csv") 

            async def example():
                tc = AsyncTimeCopilot(llm="openai:gpt-4o")
                await tc.forecast(df, h=12, freq="MS")
                async with tc.query_stream("Which model performed best?") as result:
                    async for text in result.stream(debounce_by=0.01):
                        print(text, end="", flush=True)
            
            asyncio.run(example())
            ```
        Note:
            The class is not queryable until the `forecast` method has been
            called.
        """
        # fmt: on
        self._maybe_raise_if_not_queryable()
        if await self._maybe_rerun(query):
            await self.analyze(
                df=self.dataset.input_df,
                query=query,
                target=self.dataset.target,
                X_df=self.dataset.raw_X_df,
                plot=False,
            )

        # Build conversation context with history
        conversation_context = self._build_conversation_context(query)

        async with self.query_agent.run_stream(
            user_prompt=conversation_context,
            deps=self.dataset,
        ) as result:
            # Store the conversation in history after streaming completes
            # Note: We'll store the final result when the stream is consumed
            yield result

            # Store conversation after streaming (this might not capture the full
            # response)
            # For streaming, we'll store what we can
            self.conversation_history.append(
                {"user": query, "assistant": "[Streaming response - see above]"}
            )

    async def query(  # type: ignore[override]
        self,
        query: str,
    ) -> AgentRunResult[str]:
        # fmt: off
        """
        Asynchronously ask a follow-up question about the forecast, 
        model evaluation, or time series features.

        This method enables chat-like, interactive querying after a forecast
        has been run. The agent will use the stored dataframes (`fcst_df`,
        `eval_df`, `features_df`) and the original dataset to answer the user's
        question in a data-driven manner. Typical queries include asking about
        the best model, forecasted values, or time series characteristics.

        Args:
            query: The user's follow-up question. This can be about model
                performance, forecast results, or time series features.

        Returns:
            AgentRunResult[str]: The agent's answer as a string. Use
                `result.output` to access the answer.

        Raises:
            ValueError: If the class is not ready for querying (i.e., forecast
                has not been run and required dataframes are missing).

        Example:
            ```python
            import asyncio

            import pandas as pd
            from timecopilot import AsyncTimeCopilot

            df = pd.read_csv("https://timecopilot.s3.amazonaws.com/public/data/air_passengers.csv") 

            async def example():
                tc = AsyncTimeCopilot(llm="openai:gpt-4o")
                await tc.forecast(df, h=12, freq="MS")
                answer = await tc.query("Which model performed best?")
                print(answer.output)

            asyncio.run(example())
            ```
        Note:
            The class is not queryable until the `forecast` method has been
            called.
        """
        # fmt: on
        self._maybe_raise_if_not_queryable()
        if await self._maybe_rerun(query):
            await self.analyze(
                df=self.dataset.input_df,
                query=query,
                target=self.dataset.target,
                X_df=self.dataset.raw_X_df,
                plot=False,
            )

        # Build conversation context with history
        conversation_context = self._build_conversation_context(query)

        result = await self.query_agent.run(
            user_prompt=conversation_context,
            deps=self.dataset,
        )

        # Store the conversation in history
        self.conversation_history.append({"user": query, "assistant": result.output})

        return result
