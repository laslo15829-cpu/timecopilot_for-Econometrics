import os
from collections.abc import Callable
from itertools import product
from multiprocessing import current_process
from typing import Any, Literal

import numpy as np
import pandas as pd
from arch import arch_model
from arch import univariate as arch_univariate
from statsforecast import StatsForecast
from statsforecast.models import (
    _TS as StatsForecastModel,
)
from statsforecast.models import (
    ADIDA as _ADIDA,
)
from statsforecast.models import (
    ARIMA as _ARIMA,
)
from statsforecast.models import (
    IMAPA as _IMAPA,
)
from statsforecast.models import (
    MSTL as _MSTL,
)
from statsforecast.models import (
    AutoARIMA as _AutoARIMA,
)
from statsforecast.models import (
    AutoCES as _AutoCES,
)
from statsforecast.models import (
    AutoETS as _AutoETS,
)
from statsforecast.models import (
    CrostonClassic as _CrostonClassic,
)
from statsforecast.models import (
    DynamicOptimizedTheta as _DynamicOptimizedTheta,
)
from statsforecast.models import (
    HistoricAverage as _HistoricAverage,
)
from statsforecast.models import (
    SeasonalNaive as _SeasonalNaive,
)
from statsforecast.models import (
    Theta as _Theta,
)
from statsforecast.models import (
    ZeroModel as _ZeroModel,
)
from statsforecast.utils import ConformalIntervals

from .utils.forecaster import (
    Forecaster,
    LogVarianceForecaster,
    QuantileConverter,
    VolatilityFit,
    VolatilityForecaster,
    get_seasonality,
    log_squares,
)

os.environ["NIXTLA_ID_AS_COL"] = "true"


def run_statsforecast_model(
    model: StatsForecastModel,
    df: pd.DataFrame,
    h: int,
    freq: str,
    level: list[int | float] | None,
    quantiles: list[float] | None,
    X_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Forecast with one statsforecast model. With `X_df` (future values of
    the exogenous columns of `df`), the model uses them as regressors."""
    # Use n_jobs=1 when running in a daemon process (e.g. Dask/Fugue worker)
    # to avoid "daemonic processes are not allowed to have children"
    n_jobs = 1 if current_process().daemon else -1
    sf = StatsForecast(
        models=[model],
        freq=freq,
        n_jobs=n_jobs,
        fallback_model=_SeasonalNaive(
            season_length=get_seasonality(freq),
        ),
    )
    qc = QuantileConverter(level=level, quantiles=quantiles)
    fcst_df = sf.forecast(df=df, h=h, level=qc.level, X_df=X_df)
    fcst_df = qc.maybe_convert_level_to_quantiles(
        df=fcst_df,
        # statsforecast's _TS base does not declare alias; every model sets it.
        models=[model.alias],  # type: ignore[attr-defined]
    )
    return fcst_df


def _with_exog(
    df: pd.DataFrame, X_df: pd.DataFrame | None, futr_exog_list: list[str] | None
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The history and future frames of a statsforecast model that takes
    exogenous regressors: the series alone without `X_df`, else the series
    and the exogenous columns named in `futr_exog_list` (default: all the
    columns of `X_df`)."""
    keys = ["unique_id", "ds"]
    if X_df is None:
        return df[[*keys, "y"]], None
    cols = futr_exog_list or [c for c in X_df.columns if c not in keys]
    return df[[*keys, "y", *cols]], X_df[keys + cols]


class ADIDA(Forecaster):
    """
    ADIDA (Aggregate-Disaggregate Intermittent Demand Approach) model for
    intermittent demand forecasting. Useful for series with many zero values.
    """

    supported_targets = frozenset({"mean"})

    def __init__(
        self,
        alias: str = "ADIDA",
        prediction_intervals: ConformalIntervals | None = None,
    ):
        """
        Args:
            alias (str): Custom name of the model.
            prediction_intervals (ConformalIntervals, optional): Information to
                compute conformal prediction intervals.
        """
        self.alias = alias
        self.prediction_intervals = prediction_intervals

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        inferred_freq = self._maybe_infer_freq(df, freq)
        fcst_df = run_statsforecast_model(
            model=_ADIDA(alias=self.alias),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
        )
        return fcst_df


class AutoARIMA(Forecaster):
    """
    AutoARIMA automatically selects the best ARIMA (AutoRegressive Integrated
    Moving Average) model using an information criterion (default: AICc).
    Suitable for univariate time series with trend and seasonality.
    """

    supported_targets = frozenset({"mean"})

    def __init__(
        self,
        d: int | None = None,
        D: int | None = None,
        max_p: int = 5,
        max_q: int = 5,
        max_P: int = 2,
        max_Q: int = 2,
        max_order: int = 5,
        max_d: int = 2,
        max_D: int = 1,
        start_p: int = 2,
        start_q: int = 2,
        start_P: int = 1,
        start_Q: int = 1,
        stationary: bool = False,
        seasonal: bool = True,
        ic: str = "aicc",
        stepwise: bool = True,
        nmodels: int = 94,
        trace: bool = False,
        approximation: bool | None = False,
        method: str | None = None,
        truncate: bool | None = None,
        test: str = "kpss",
        test_kwargs: str | None = None,
        seasonal_test: str = "seas",
        seasonal_test_kwargs: dict | None = None,
        allowdrift: bool = True,
        allowmean: bool = True,
        blambda: float | None = None,
        biasadj: bool = False,
        season_length: int | None = None,
        alias: str = "AutoARIMA",
        prediction_intervals: ConformalIntervals | None = None,
    ):
        """
        Args:
            d (int, optional): Order of first-differencing.
            D (int, optional): Order of seasonal-differencing.
            max_p (int): Max autoregressives p.
            max_q (int): Max moving averages q.
            max_P (int): Max seasonal autoregressives P.
            max_Q (int): Max seasonal moving averages Q.
            max_order (int): Max p+q+P+Q value if not stepwise selection.
            max_d (int): Max non-seasonal differences.
            max_D (int): Max seasonal differences.
            start_p (int): Starting value of p in stepwise procedure.
            start_q (int): Starting value of q in stepwise procedure.
            start_P (int): Starting value of P in stepwise procedure.
            start_Q (int): Starting value of Q in stepwise procedure.
            stationary (bool): If True, restricts search to stationary models.
            seasonal (bool): If False, restricts search to non-seasonal models.
            ic (str): Information criterion to be used in model selection.
            stepwise (bool): If True, will do stepwise selection (faster).
            nmodels (int): Number of models considered in stepwise search.
            trace (bool): If True, the searched ARIMA models is reported.
            approximation (bool, optional): If True, conditional sums-of-squares
                estimation, final MLE.
            method (str, optional): Fitting method between maximum likelihood or
                sums-of-squares.
            truncate (bool, optional): Observations truncated series used in model
                selection.
            test (str): Unit root test to use. See `ndiffs` for details.
            test_kwargs (str, optional): Unit root test additional arguments.
            seasonal_test (str): Selection method for seasonal differences.
            seasonal_test_kwargs (dict, optional): Seasonal unit root test arguments.
            allowdrift (bool): If True, drift models terms considered.
            allowmean (bool): If True, non-zero mean models considered.
            blambda (float, optional): Box-Cox transformation parameter.
            biasadj (bool): Use adjusted back-transformed mean Box-Cox.
            season_length (int, optional): Number of observations per unit of time.
                If None, it will be inferred automatically using
                [`get_seasonality`][timecopilot.models.utils.forecaster.get_seasonality].
            alias (str): Custom name of the model.
            prediction_intervals (ConformalIntervals, optional): Information to
                compute conformal prediction intervals.
        """
        self.d = d
        self.D = D
        self.max_p = max_p
        self.max_q = max_q
        self.max_P = max_P
        self.max_Q = max_Q
        self.max_order = max_order
        self.max_d = max_d
        self.max_D = max_D
        self.start_p = start_p
        self.start_q = start_q
        self.start_P = start_P
        self.start_Q = start_Q
        self.stationary = stationary
        self.seasonal = seasonal
        self.ic = ic
        self.stepwise = stepwise
        self.nmodels = nmodels
        self.trace = trace
        self.approximation = approximation
        self.method = method
        self.truncate = truncate
        self.test = test
        self.test_kwargs = test_kwargs
        self.seasonal_test = seasonal_test
        self.seasonal_test_kwargs = seasonal_test_kwargs
        self.allowdrift = allowdrift
        self.allowmean = allowmean
        self.blambda = blambda
        self.biasadj = biasadj
        self.season_length = season_length
        self.alias = alias
        self.prediction_intervals = prediction_intervals

    selects_specification = True
    exogenous = True
    """statsforecast's ARIMA takes exogenous regressors (ARIMAX)."""

    def fixed_specification(
        self, y: np.ndarray, freq: str, X: np.ndarray | None = None
    ) -> "FixedSpecification":
        """The ARIMA order chosen by AutoARIMA on y, as a fixed-order ARIMA.
        With X (exogenous regressors), the order is that of the regression
        errors (regression with ARIMA errors)."""
        season_length = self._maybe_get_seasonality(freq)
        fit = self.statsforecast_model(season_length).fit(np.asarray(y, float), X)
        # statsforecast keeps the order as R's arima does: (p, q, P, Q, s, d, D)
        p, q, P, Q, s, d, D = fit.model_["arma"]
        coef = fit.model_["coef"]
        spec = {"order": (p, d, q), "seasonal_order": (P, D, Q), "season_length": s}
        model = _ARIMA(
            **spec,
            include_mean="intercept" in coef,
            include_drift="drift" in coef,
            blambda=self.blambda,
            biasadj=self.biasadj,
            alias=self.alias,
        )
        return FixedSpecification(model, spec)

    def statsforecast_model(self, season_length: int) -> _AutoARIMA:
        """The statsforecast AutoARIMA, with this wrapper's settings."""
        return _AutoARIMA(
            d=self.d,
            D=self.D,
            max_p=self.max_p,
            max_q=self.max_q,
            max_P=self.max_P,
            max_Q=self.max_Q,
            max_order=self.max_order,
            max_d=self.max_d,
            max_D=self.max_D,
            start_p=self.start_p,
            start_q=self.start_q,
            start_P=self.start_P,
            start_Q=self.start_Q,
            stationary=self.stationary,
            seasonal=self.seasonal,
            ic=self.ic,
            stepwise=self.stepwise,
            nmodels=self.nmodels,
            trace=self.trace,
            approximation=self.approximation,
            method=self.method,
            truncate=self.truncate,
            test=self.test,
            test_kwargs=self.test_kwargs,
            seasonal_test=self.seasonal_test,
            seasonal_test_kwargs=self.seasonal_test_kwargs,
            allowdrift=self.allowdrift,
            allowmean=self.allowmean,
            blambda=self.blambda,
            biasadj=self.biasadj,
            season_length=season_length,
            alias=self.alias,
        )

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
        X_df: pd.DataFrame | None = None,
        futr_exog_list: list[str] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        inferred_freq = self._maybe_infer_freq(df, freq)
        season_length = self._maybe_get_seasonality(inferred_freq)
        df, X_df = _with_exog(df, X_df, futr_exog_list)
        fcst_df = run_statsforecast_model(
            model=self.statsforecast_model(season_length),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
            X_df=X_df,
        )
        return fcst_df


class AutoCES(Forecaster):
    """
    AutoCES automatically selects the best Complex Exponential Smoothing (CES)
    model using an information criterion (default: AICc). Suitable for
    univariate time series with trend and seasonality.
    """

    supported_targets = frozenset({"mean"})

    def __init__(
        self,
        season_length: int | None = None,
        model: str = "Z",
        alias: str = "AutoCES",
        prediction_intervals: ConformalIntervals | None = None,
    ):
        """
        Args:
            season_length (int, optional): Number of observations per unit of time.
                If None, it will be inferred automatically using
                [`get_seasonality`][timecopilot.models.utils.forecaster.get_seasonality].
            model (str): CES model string (e.g., "Z").
            alias (str): Custom name of the model.
            prediction_intervals (ConformalIntervals, optional): Information to
                compute conformal prediction intervals.
        """
        self.season_length = season_length
        self.model = model
        self.alias = alias
        self.prediction_intervals = prediction_intervals

    selects_specification = True

    def fixed_specification(
        self, y: np.ndarray, freq: str, X: np.ndarray | None = None
    ) -> "FixedSpecification":
        """The CES type chosen on y (N, S, P or F), kept fixed."""
        season_length = self._maybe_get_seasonality(freq)
        fit = _AutoCES(season_length=season_length, model=self.model).fit(
            np.asarray(y, float)
        )
        spec = {"model": fit.model_["seasontype"], "season_length": season_length}
        return FixedSpecification(_AutoCES(**spec, alias=self.alias), spec)

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        inferred_freq = self._maybe_infer_freq(df, freq)
        season_length = self._maybe_get_seasonality(inferred_freq)
        fcst_df = run_statsforecast_model(
            model=_AutoCES(
                season_length=season_length,
                model=self.model,
                alias=self.alias,
            ),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
        )
        return fcst_df


class AutoETS(Forecaster):
    """
    AutoETS automatically selects the best Error, Trend, Seasonality (ETS)
    model using an information criterion (default: AICc). Suitable for
    univariate time series with trend and seasonality.
    """

    supported_targets = frozenset({"mean"})

    def __init__(
        self,
        season_length: int | None = None,
        model: str = "ZZZ",
        damped: bool | None = None,
        phi: float | None = None,
        alias: str = "AutoETS",
        prediction_intervals: ConformalIntervals | None = None,
    ):
        """
        Args:
            season_length (int, optional): Number of observations per unit of time.
                If None, it will be inferred automatically using
                [`get_seasonality`][timecopilot.models.utils.forecaster.get_seasonality].
            model (str): ETS model string (e.g., "ZZZ").
            damped (bool, optional): Whether to use a damped trend.
            phi (float, optional): Damping parameter.
            alias (str): Custom name of the model.
            prediction_intervals (ConformalIntervals, optional): Information to
                compute conformal prediction intervals.
        """
        self.season_length = season_length
        self.model = model
        self.damped = damped
        self.phi = phi
        self.alias = alias
        self.prediction_intervals = prediction_intervals

    selects_specification = True

    def fixed_specification(
        self, y: np.ndarray, freq: str, X: np.ndarray | None = None
    ) -> "FixedSpecification":
        """The ETS components chosen on y (error, trend, season, damping),
        kept fixed: a fully specified model has nothing left to choose."""
        season_length = self._maybe_get_seasonality(freq)
        fit = _AutoETS(
            season_length=season_length,
            model=self.model,
            damped=self.damped,
            phi=self.phi,
        ).fit(np.asarray(y, float))
        error, trend, season, damped = fit.model_["components"]
        spec = {
            "model": error + trend + season,
            "damped": damped == "D",
            "season_length": season_length,
        }
        return FixedSpecification(
            _AutoETS(**spec, phi=self.phi, alias=self.alias), spec
        )

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        inferred_freq = self._maybe_infer_freq(df, freq)
        season_length = self._maybe_get_seasonality(inferred_freq)
        fcst_df = run_statsforecast_model(
            model=_AutoETS(
                season_length=season_length,
                model=self.model,
                damped=self.damped,
                phi=self.phi,
                alias=self.alias,
            ),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
        )
        # kept for inference_text, which refits only when the report asks
        self._last_data = (df[["unique_id", "ds", "y"]], season_length)
        return fcst_df

    ETS_PARAMS = ("alpha", "beta", "gamma", "phi")
    """The smoothing parameters at the head of statsforecast's model_["par"]
    (nan: not in the chosen model)."""

    def inference_text(self) -> str:
        """The ETS chosen for each series of the last forecast (error, trend,
        season, damping) with its smoothing parameters and AICc, as
        statsforecast estimates them on the same data. statsforecast gives no
        standard errors for ETS."""
        data = getattr(self, "_last_data", None)
        if data is None:
            return ""
        df, season_length = data
        lines = []
        for uid, s in df.groupby("unique_id", sort=False):
            fit = _AutoETS(
                season_length=season_length,
                model=self.model,
                damped=self.damped,
                phi=self.phi,
            ).fit(s["y"].to_numpy(dtype=float))
            m = fit.model_
            error, trend, season, damped = m["components"]
            par = ", ".join(
                f"{name}={value:.4f}"
                for name, value in zip(self.ETS_PARAMS, m["par"], strict=False)
                if np.isfinite(value)
            )
            trend += "d" if damped == "D" else ""
            lines.append(
                f"{uid}: {self.alias} ETS({error},{trend},{season}); {par}; "
                f"AICc={m['aicc']:.4g} (statsforecast gives no standard errors "
                "for ETS)"
            )
        return "\n".join(lines)


class CrostonClassic(Forecaster):
    """
    CrostonClassic model for intermittent demand forecasting.
    """

    supported_targets = frozenset({"mean"})

    def __init__(
        self,
        alias: str = "CrostonClassic",
        prediction_intervals: ConformalIntervals | None = None,
    ):
        """
        Args:
            alias (str): Custom name of the model.
            prediction_intervals (ConformalIntervals, optional): Information to
                compute conformal prediction intervals.
        """
        self.alias = alias
        self.prediction_intervals = prediction_intervals

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        inferred_freq = self._maybe_infer_freq(df, freq)
        fcst_df = run_statsforecast_model(
            model=_CrostonClassic(
                alias=self.alias,
            ),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
        )
        return fcst_df


class DynamicOptimizedTheta(Forecaster):
    """
    Dynamic Optimized Theta model for univariate time series forecasting.
    """

    supported_targets = frozenset({"mean"})

    def __init__(
        self,
        season_length: int | None = None,
        alias: str = "DynamicOptimizedTheta",
    ):
        """
        Args:
            season_length (int, optional): Number of observations per unit of time.
                If None, it will be inferred automatically using
                [`get_seasonality`][timecopilot.models.utils.forecaster.get_seasonality].
            alias (str): Custom name of the model.
        """
        self.season_length = season_length
        self.alias = alias

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        inferred_freq = self._maybe_infer_freq(df, freq)
        season_length = self._maybe_get_seasonality(inferred_freq)
        fcst_df = run_statsforecast_model(
            model=_DynamicOptimizedTheta(
                season_length=season_length,
                alias=self.alias,
            ),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
        )
        return fcst_df


# arch_model settings of each volatility process that AutoGARCH can try.
VOL_SPECS = {
    "GARCH": {"vol": "GARCH", "o": 0, "power": 2.0},
    "GJR": {"vol": "GARCH", "o": 1, "power": 2.0},
    "TARCH": {"vol": "GARCH", "o": 1, "power": 1.0},
    "EGARCH": {"vol": "EGARCH", "o": 1, "power": 2.0},
    "APARCH": {"vol": "APARCH", "o": 1, "power": 2.0},
    "FIGARCH": {"vol": "FIGARCH", "o": 0, "power": 2.0},
}


ForecastMethod = Literal["analytic", "simulation", "bootstrap"]
"""The forecast methods of arch's ARCHModelResult.forecast."""


def _forecast_method(
    vol: str, power: float, h: int, method: ForecastMethod
) -> ForecastMethod:
    """arch has no analytic forecast beyond one step for these processes."""
    if h > 1 and method == "analytic" and (vol in ("EGARCH", "APARCH") or power != 2):
        return "simulation"
    return method


def _persistence(vol: str, power: float, params: dict) -> float:
    """alpha + beta + gamma / 2 for a GARCH or GJR, beta for an EGARCH.

    nan when there is no simple formula (APARCH, FIGARCH, TARCH): the report
    then says n/a rather than a wrong number.
    """

    def total(prefix):
        return sum(v for k, v in params.items() if k.startswith(prefix))

    if vol == "EGARCH":
        return total("beta")
    if vol in ("APARCH", "FIGARCH") or power != 2:
        return float("nan")
    return total("alpha") + total("beta") + total("gamma") / 2


def _inference(res) -> dict:
    """Standard errors and p-values of an arch result, as VolatilityFit fields.
    arch's default covariance is the robust one (Bollerslev-Wooldridge)."""
    return {
        "std_errors": {k: float(v) for k, v in res.std_err.items()},
        "pvalues": {k: float(v) for k, v in res.pvalues.items()},
    }


BOUND_TOLERANCE = 1e-6
"""Distance to an inequality constraint of arch under which a parameter is
read as at its bound (far below the 4 decimals printed in the report)."""


def _at_bound(res) -> tuple[str, ...]:
    """Variance parameters on a bound of their space (e.g. alpha = 0), from
    the inequality constraints of arch's volatility process (rows that bind
    a single parameter). There the usual standard errors and p-values are
    not valid: the estimate's distribution is not normal at a boundary
    (Andrews, 1999)."""
    vol = res.model.volatility
    a, b = vol.constraints()
    start = res.model.num_params  # the mean parameters come first
    names = list(res.params.index[start : start + vol.num_params])
    x = np.asarray(res.params, dtype=float)[start : start + vol.num_params]
    if not a.size or len(names) != a.shape[1]:
        return ()
    slack = a @ x - b
    return tuple(
        names[int(np.flatnonzero(row)[0])]
        for row, gap in zip(a, slack, strict=True)
        if np.count_nonzero(row) == 1 and gap < BOUND_TOLERANCE
    )


def _arch_fit(res, spec: dict, mean_forecast=()) -> VolatilityFit:
    """The VolatilityFit of an estimated arch model."""
    params = {k: float(v) for k, v in res.params.items()}
    return VolatilityFit(
        params=params,
        dist=spec["dist"],
        persistence=_persistence(spec["vol"], spec["power"], params),
        mean_forecast=tuple(float(m) for m in mean_forecast),
        at_bound=_at_bound(res),
        **_inference(res),
    )


class GARCH(VolatilityForecaster):
    """
    GARCH-family model (via the `arch` library) that forecasts the conditional
    variance of returns. `y` must already hold returns (preferably x100).
    Default: GARCH(1,1), zero mean, Student's t innovations.
    """

    supported_targets = frozenset({"variance"})

    def __init__(
        self,
        mean: str = "Zero",
        lags: int | list[int] = 0,
        vol: str = "GARCH",
        p: int | list[int] = 1,
        o: int = 0,
        q: int = 1,
        power=2.0,
        dist: str = "t",
        method: ForecastMethod = "analytic",
        simulations: int = 1000,
        alias: str = "GARCH",
    ):
        """
        Args:
            mean (str): Mean model: "Zero", "Constant", "AR", "HAR".
            lags (int | list[int]): Lags of the mean model (0 if "Constant").
            vol (str): Volatility process: "GARCH", "ARCH", "EGARCH", ...
            p (int | list[int]): Order of the symmetric shocks (ARCH terms).
            o (int): Order of the asymmetric shocks (1 for GJR/TARCH).
            q (int): Order of the lagged variance (GARCH terms).
            power (float): 2.0 for GARCH, 1.0 for TARCH.
            dist (str): Innovations: "normal", "t", "skewt", "ged".
            method (str): "analytic", "simulation" or "bootstrap".
            simulations (int): Number of paths when method is not "analytic".
            alias (str): Name of the forecast column.
        """
        self.mean = mean
        self.lags = lags
        self.vol = vol
        self.p = p
        self.o = o
        self.q = q
        self.power = power
        self.dist = dist
        self.method = method
        self.simulations = simulations
        self.alias = alias

    def _spec(self) -> dict:
        """arch_model arguments of this model."""
        return {
            "mean": self.mean,
            "lags": self.lags,
            "vol": self.vol,
            "p": self.p,
            "o": self.o,
            "q": self.q,
            "power": self.power,
            "dist": self.dist,
        }

    def _forecast_variance(self, y: np.ndarray, h: int) -> np.ndarray:
        spec = self._spec()
        res = arch_model(y, rescale=False, **spec).fit(disp="off", show_warning=False)
        if res.convergence_flag != 0:
            raise RuntimeError("GARCH estimation did not converge")
        fcst = res.forecast(
            horizon=h,
            method=_forecast_method(self.vol, self.power, h, self.method),
            simulations=self.simulations,
            random_state=np.random.RandomState(0),
            reindex=False,
        )
        mean = () if self.mean == "Zero" else fcst.mean.to_numpy()[-1]
        self._last_fit = _arch_fit(res, spec, mean)
        self._last_std_resid = np.asarray(res.std_resid, dtype=float)
        return fcst.variance.to_numpy()[-1]


class GJRGARCH(GARCH):
    """GJR-GARCH(1,1): a negative return raises the variance more (leverage)."""

    supported_targets = frozenset({"variance"})

    def __init__(self, dist: str = "t", alias: str = "GJRGARCH", **kwargs):
        super().__init__(vol="GARCH", o=1, dist=dist, alias=alias, **kwargs)


class TARCH(GARCH):
    """TARCH / ZARCH(1,1): GJR on the standard deviation instead of the variance."""

    supported_targets = frozenset({"variance"})

    def __init__(self, dist: str = "t", alias: str = "TARCH", **kwargs):
        super().__init__(vol="GARCH", o=1, power=1.0, dist=dist, alias=alias, **kwargs)


class EGARCH(GARCH):
    """EGARCH(1,1,1): log-variance, asymmetric, no positivity constraint."""

    supported_targets = frozenset({"variance"})

    def __init__(self, dist: str = "t", alias: str = "EGARCH", **kwargs):
        super().__init__(vol="EGARCH", o=1, dist=dist, alias=alias, **kwargs)


class APARCH(GARCH):
    """APARCH(1,1,1): asymmetric, with the power delta estimated."""

    supported_targets = frozenset({"variance"})

    def __init__(self, dist: str = "t", alias: str = "APARCH", **kwargs):
        super().__init__(vol="APARCH", o=1, dist=dist, alias=alias, **kwargs)


class FIGARCH(GARCH):
    """FIGARCH(1,d,1): long memory in the variance (fractional d)."""

    supported_targets = frozenset({"variance"})

    def __init__(self, dist: str = "t", alias: str = "FIGARCH", **kwargs):
        super().__init__(vol="FIGARCH", dist=dist, alias=alias, **kwargs)


class HARCH(GARCH):
    """HARCH (Muller et al., 1997): the variance depends on the averages of
    squared returns over 1, 5 and 22 days (arch's HARCH process)."""

    supported_targets = frozenset({"variance"})

    def __init__(
        self,
        lags: list[int] | None = None,
        dist: str = "t",
        alias: str = "HARCH",
        **kwargs,
    ):
        super().__init__(
            vol="HARCH", p=lags or [1, 5, 22], dist=dist, alias=alias, **kwargs
        )


class ARGARCH(GARCH):
    """AR(1)-GARCH(1,1): constant plus first-order autoregression in the mean
    of the returns, GARCH(1,1) variance (arch ARX mean)."""

    supported_targets = frozenset({"variance"})

    def __init__(
        self, lags: int = 1, dist: str = "t", alias: str = "ARGARCH", **kwargs
    ):
        super().__init__(mean="AR", lags=lags, dist=dist, alias=alias, **kwargs)


class HARGARCH(GARCH):
    """HAR-GARCH(1,1): the mean of the returns depends on their averages over
    1, 5 and 22 days (arch HARX mean, Corsi's lags), GARCH(1,1) variance."""

    supported_targets = frozenset({"variance"})

    def __init__(
        self,
        lags: list[int] | None = None,
        dist: str = "t",
        alias: str = "HARGARCH",
        **kwargs,
    ):
        super().__init__(
            mean="HAR", lags=lags or [1, 5, 22], dist=dist, alias=alias, **kwargs
        )


class GARCHInMean(VolatilityForecaster):
    """GARCH(1,1)-in-mean (Engle, Lilien and Robins, 1987): the expected
    return is c + kappa * sigma**2, a risk premium (arch ARCHInMean).

    arch estimates the model but does not forecast it: the variance path is
    forecast by arch's own GARCH process (`volatility.forecast`) from the
    estimated parameters and residuals, and the mean follows from it.
    """

    supported_targets = frozenset({"variance"})

    def __init__(
        self,
        form: Literal["var", "vol", "log"] = "var",
        dist: str = "t",
        alias: str = "GARCHInMean",
    ):
        """
        Args:
            form (str): "var" (kappa * sigma**2), "vol" (kappa * sigma) or
                "log" (kappa * log sigma**2), as in arch.
            dist (str): Innovations: "normal", "t", "skewt", "ged".
            alias (str): Name of the forecast column.
        """
        self.form = form
        self.dist = dist
        self.alias = alias

    def _forecast_variance(self, y: np.ndarray, h: int) -> np.ndarray:
        model = arch_univariate.ARCHInMean(
            y,
            volatility=arch_univariate.GARCH(),
            distribution=_ARCH_DISTS[self.dist](),
            form=self.form,
        )
        res = model.fit(disp="off", show_warning=False)
        if res.convergence_flag != 0:
            raise RuntimeError(f"{self.alias} estimation did not converge")
        vol = model.volatility
        n_mean = model.num_params
        vol_params = res.params.iloc[n_mean : n_mean + vol.num_params].to_numpy()
        resid = np.asarray(res.resid)
        forecasts = vol.forecast(
            vol_params,
            resid,
            vol.backcast(resid),
            vol.variance_bounds(resid),
            start=len(y) - 1,
            horizon=h,
        ).forecasts
        if forecasts is None:  # arch types it Optional; it is set for start >= 0
            raise RuntimeError(f"{self.alias}: arch returned no variance forecast")
        variance = forecasts[-1]
        premium = {"var": variance, "vol": np.sqrt(variance), "log": np.log(variance)}
        mean = res.params["Const"] + res.params["kappa"] * premium[self.form]
        params = {k: float(v) for k, v in res.params.items()}
        self._last_std_resid = np.asarray(res.std_resid, dtype=float)
        self._last_fit = VolatilityFit(
            params=params,
            dist=self.dist,
            persistence=params["alpha[1]"] + params["beta[1]"],
            mean_forecast=tuple(float(m) for m in mean),
            **_inference(res),
        )
        return variance


# arch distribution class of each `dist` name of arch_model. Typed as
# constructors: the dict's inferred value type would be the abstract base
# Distribution, which mypy refuses to instantiate.
_ARCH_DISTS: dict[str, Callable[[], arch_univariate.Distribution]] = {
    "normal": arch_univariate.Normal,
    "t": arch_univariate.StudentsT,
    "skewt": arch_univariate.SkewStudent,
    "ged": arch_univariate.GeneralizedError,
}


class ArchVolatility(VolatilityForecaster):
    """A volatility process of `arch` that arch_model cannot build by name
    (EWMAVariance, RiskMetrics2006, MIDASHyperbolic, ConstantVariance), with
    a zero mean. Subclasses only say which process, and its persistence."""

    supported_targets = frozenset({"variance"})

    def __init__(self, dist: str, alias: str):
        """
        Args:
            dist (str): Innovations: "normal", "t", "skewt", "ged".
            alias (str): Name of the forecast column.
        """
        self.dist = dist
        self.alias = alias

    estimated = True
    """False for a process with nothing to estimate (EWMA, RiskMetrics2006):
    its one-day-ahead forecasts are then the recursion over the whole sample,
    each using only the returns before its day. The starting values of the
    recursion (arch's backcast) are computed on the returns before the first
    test day only."""

    def _process(self):
        """The arch volatility process."""
        raise NotImplementedError

    def _model(self, y: np.ndarray):
        return arch_univariate.ZeroMean(
            y,
            volatility=self._process(),
            distribution=_ARCH_DISTS[self.dist](),
            rescale=False,
        )

    def _persistence(self, params: dict) -> float:
        return float("nan")

    def _forecast_variance(self, y: np.ndarray, h: int) -> np.ndarray:
        res = self._model(y).fit(disp="off", show_warning=False)
        if res.convergence_flag != 0:
            raise RuntimeError(f"{self.alias} estimation did not converge")
        params = {k: float(v) for k, v in res.params.items()} or self._fixed_params()
        self._last_std_resid = np.asarray(res.std_resid, dtype=float)
        self._last_fit = VolatilityFit(
            params=params,
            dist=self.dist,
            persistence=self._persistence(params),
            **(_inference(res) if len(res.params) else {}),
        )
        return res.forecast(horizon=h, reindex=False).variance.to_numpy()[-1]

    def one_step_variance(self, y, n_test):
        if self.estimated:
            return super().one_step_variance(y, n_test)
        y = np.asarray(y, dtype=float)
        # arch's default backcast weights the squared returns of the whole
        # sample: for the slow EWMAs of RiskMetrics2006 (decays of hundreds of
        # days) it reaches the test days. Computed on the days before them.
        backcast = self._process().backcast(y[: len(y) - n_test])
        res = self._model(y).fit(disp="off", show_warning=False, backcast=backcast)
        sigma2 = np.asarray(res.conditional_volatility) ** 2
        fit = VolatilityFit(
            params=self._fixed_params(), dist=self.dist, persistence=1.0
        )
        return sigma2[-n_test:], [fit] * n_test

    def _fixed_params(self) -> dict:
        """The set parameters of a process with nothing to estimate."""
        return {}


class EWMA(ArchVolatility):
    """
    RiskMetrics (1994) exponentially weighted moving average of squared
    returns (arch's EWMAVariance). Baseline for the variance target, like
    SeasonalNaive for the mean. Nothing is estimated: lam is fixed.
    """

    supported_targets = frozenset({"variance"})
    estimated = False

    def __init__(self, lam: float = 0.94, alias: str = "EWMA"):
        """
        Args:
            lam (float): Decay factor, between 0 and 1 (0.94 for daily data).
            alias (str): Name of the forecast column.
        """
        super().__init__(dist="normal", alias=alias)
        self.lam = lam

    def _process(self):
        return arch_univariate.EWMAVariance(lam=self.lam)

    def _fixed_params(self) -> dict:
        return {"lam": self.lam}

    def _persistence(self, params: dict) -> float:
        return 1.0


class RiskMetrics2006(ArchVolatility):
    """RiskMetrics 2006 (Zumbach): a mix of EWMAs with decays from 4 to 512
    days (arch's RiskMetrics2006). Nothing is estimated."""

    supported_targets = frozenset({"variance"})
    estimated = False

    def __init__(self, alias: str = "RiskMetrics2006"):
        super().__init__(dist="normal", alias=alias)

    def _process(self):
        return arch_univariate.RiskMetrics2006()

    def _fixed_params(self) -> dict:
        """arch's settings of the process (Zumbach, 2006), read from it."""
        process = self._process()
        return {k: float(getattr(process, k)) for k in ("tau0", "tau1", "kmax", "rho")}

    def _persistence(self, params: dict) -> float:
        return 1.0


class MIDASHyperbolic(ArchVolatility):
    """MIDAS with hyperbolic weights (Ghysels et al.; arch's MIDASHyperbolic):
    slowly decaying weights on past squared returns, long memory with few
    parameters. Persistence = alpha + gamma / 2 (the weights sum to 1)."""

    supported_targets = frozenset({"variance"})

    def __init__(self, m: int = 22, dist: str = "t", alias: str = "MIDASHyperbolic"):
        """
        Args:
            m (int): Number of lagged returns in the weights.
            dist (str): Innovations: "normal", "t", "skewt", "ged".
            alias (str): Name of the forecast column.
        """
        super().__init__(dist=dist, alias=alias)
        self.m = m

    def _process(self):
        return arch_univariate.MIDASHyperbolic(m=self.m)

    def _persistence(self, params: dict) -> float:
        return params.get("alpha", 0.0) + params.get("gamma", 0.0) / 2


class ConstantVariance(ArchVolatility):
    """Constant variance estimated by maximum likelihood (arch's
    ConstantVariance): the simplest benchmark, no volatility dynamics."""

    supported_targets = frozenset({"variance"})

    def __init__(self, dist: str = "t", alias: str = "ConstantVariance"):
        super().__init__(dist=dist, alias=alias)

    def _persistence(self, params: dict) -> float:
        return 0.0

    def _process(self):
        return arch_univariate.ConstantVariance()


class AutoGARCH(VolatilityForecaster):
    """
    Automatic GARCH-family selection, like AutoARIMA for the mean: fits a grid
    of models with `arch` and keeps the one with the lowest information
    criterion. `y` must already hold returns (preferably x100).
    """

    supported_targets = frozenset({"variance"})

    def __init__(
        self,
        vols: tuple[str, ...] = (
            "GARCH",
            "GJR",
            "TARCH",
            "EGARCH",
            "APARCH",
            "FIGARCH",
        ),
        max_p: int = 2,
        max_q: int = 2,
        dists: tuple[str, ...] = ("normal", "t", "skewt", "ged"),
        mean: str = "Zero",
        ic: str = "bic",
        simulations: int = 1000,
        alias: str = "AutoGARCH",
    ):
        """
        Args:
            vols (tuple[str, ...]): Volatility processes to try, among the
                keys of VOL_SPECS: "GARCH", "GJR", "TARCH", "EGARCH",
                "APARCH", "FIGARCH".
            max_p (int): Largest order of the shocks (ARCH terms) to try.
            max_q (int): Largest order of the lagged variance (GARCH terms).
            dists (tuple[str, ...]): Innovation distributions to try:
                "normal", "t", "skewt", "ged".
            mean (str): Mean model, shared by all candidates.
            ic (str): Selection criterion: "bic" or "aic".
            simulations (int): Number of paths for the EGARCH forecast.
            alias (str): Name of the forecast column.
        """
        self.vols = vols
        self.max_p = max_p
        self.max_q = max_q
        self.dists = dists
        self.mean = mean
        self.ic = ic
        self.simulations = simulations
        self.alias = alias

    def _forecast_variance(self, y: np.ndarray, h: int) -> np.ndarray:
        best_res, best_ic, best_spec = None, np.inf, None
        grid = product(
            self.vols, range(1, self.max_p + 1), range(1, self.max_q + 1), self.dists
        )
        for vol, p, q, dist in grid:
            if vol == "FIGARCH" and (p > 1 or q > 1):
                continue  # arch: FIGARCH takes p and q in {0, 1}
            spec: dict[str, Any] = {
                "mean": self.mean,
                **VOL_SPECS[vol],
                "p": p,
                "q": q,
                "dist": dist,
            }
            try:
                res = arch_model(y, rescale=False, **spec).fit(
                    disp="off", show_warning=False
                )
            except Exception:
                continue
            if res.convergence_flag != 0:
                continue
            value = res.bic if self.ic == "bic" else res.aic
            if value < best_ic:
                best_res, best_ic, best_spec = res, value, (vol, p, q, dist)
                self.selected_spec_ = spec
        if best_res is None:
            raise RuntimeError("no GARCH candidate converged")
        self.selected_ = best_spec
        spec = self.selected_spec_
        self._last_fit = _arch_fit(best_res, spec)
        self._last_std_resid = np.asarray(best_res.std_resid, dtype=float)
        fcst = best_res.forecast(
            horizon=h,
            method=_forecast_method(spec["vol"], spec["power"], h, "analytic"),
            simulations=self.simulations,
            random_state=np.random.RandomState(0),
            reindex=False,
        )
        return fcst.variance.to_numpy()[-1]

    def one_step_variance(self, y, n_test):
        """Rolling scheme on the specification selected once, on the returns
        before the test period: re-selecting each day would refit the whole
        grid for every test day. The selection of a previous forecast
        (selected_, selected_spec_) is restored afterwards.
        """
        saved = {
            k: getattr(self, k)
            for k in ("selected_", "selected_spec_")
            if hasattr(self, k)
        }
        y = np.asarray(y, dtype=float)
        self._forecast_variance(y[:-n_test], 1)
        chosen = GARCH(**self.selected_spec_, simulations=self.simulations)
        self.__dict__.update(saved)
        return chosen.one_step_variance(y, n_test)


class StochVol(VolatilityForecaster):
    """Stochastic volatility: log(sigma**2) follows an AR(1).

    Quasi-maximum likelihood on log(y**2) with the Kalman filter of
    statsmodels (Harvey, Ruiz and Shephard, 1994). No innovation law is
    estimated (the VaR uses the normal law). Persistence = the AR coefficient.

    The forecast of log(y**2) is mapped back to a variance by Duan's smearing,
    as in LogVarianceForecaster: c = log mean(y**2 / exp(one-step forecast of
    log(y**2))) over the estimation sample. The textbook constant of the
    normal law (E[log(eps**2)] = -1.27) and the lognormal correction assume
    normal returns; with fat tails they overstate the variance (about 16% on
    GARCH(1,1) returns with t errors, PR 20).
    """

    supported_targets = frozenset({"variance"})
    BURN_IN = 50
    """First one-step forecasts left out of the smearing (the filter starts
    from a diffuse state)."""

    def __init__(self, alias: str = "StochVol"):
        """
        Args:
            alias (str): Name of the forecast column.
        """
        self.alias = alias

    def _forecast_variance(self, y: np.ndarray, h: int) -> np.ndarray:
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        y = np.asarray(y, dtype=float)
        z, _ = log_squares(y)
        model = UnobservedComponents(z, "deterministic constant", autoregressive=1)
        res = model.fit(disp=False)
        names = list(model.param_names)
        params = {k: float(v) for k, v in zip(names, res.params, strict=True)}
        self._last_fit = VolatilityFit(
            params=params,
            dist="normal",
            persistence=params["ar.L1"],
            std_errors=dict(zip(names, map(float, res.bse), strict=True)),
            pvalues=dict(zip(names, map(float, res.pvalues), strict=True)),
        )
        # one-step forecasts of log(y**2) inside the sample, each from the
        # days before it: the smearing uses no day after the forecast origin
        fitted = np.asarray(res.fittedvalues, dtype=float)
        burn = min(self.BURN_IN, len(y) // 5)
        c = float(np.log(np.mean(y[burn:] ** 2 / np.exp(fitted[burn:]))))
        return np.exp(np.asarray(res.get_forecast(h).predicted_mean) + c)


class HistoricAverage(Forecaster):
    """
    HistoricAverage model for univariate time series forecasting.
    """

    supported_targets = frozenset({"mean"})

    def __init__(
        self,
        alias: str = "HistoricAverage",
        prediction_intervals: ConformalIntervals | None = None,
    ):
        """
        Args:
            alias (str): Custom name of the model.
            prediction_intervals (ConformalIntervals, optional): Information to
                compute conformal prediction intervals.
        """
        self.alias = alias
        self.prediction_intervals = prediction_intervals

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        inferred_freq = self._maybe_infer_freq(df, freq)
        fcst_df = run_statsforecast_model(
            model=_HistoricAverage(
                alias=self.alias,
            ),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
        )
        return fcst_df


class IMAPA(Forecaster):
    """
    IMAPA (Intermittent Demand Aggregated Moving Average) model for
    intermittent demand forecasting. Useful for series with many zero values.
    """

    supported_targets = frozenset({"mean"})

    def __init__(
        self,
        alias: str = "IMAPA",
        prediction_intervals: ConformalIntervals | None = None,
    ):
        """
        Args:
            alias (str): Custom name of the model.
            prediction_intervals (ConformalIntervals, optional): Information to
                compute conformal prediction intervals.
        """
        self.alias = alias
        self.prediction_intervals = prediction_intervals

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        inferred_freq = self._maybe_infer_freq(df, freq)
        fcst_df = run_statsforecast_model(
            model=_IMAPA(
                alias=self.alias,
            ),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
        )
        return fcst_df


class SeasonalNaive(Forecaster):
    """
    SeasonalNaive model for univariate time series forecasting.
    """

    supported_targets = frozenset({"mean"})

    def __init__(
        self,
        season_length: int | None = None,
        alias: str = "SeasonalNaive",
    ):
        """
        Args:
            season_length (int, optional): Number of observations per unit of time.
                If None, it will be inferred automatically using
                [`get_seasonality`][timecopilot.models.utils.forecaster.get_seasonality].
            alias (str): Custom name of the model.
        """
        self.season_length = season_length
        self.alias = alias

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        inferred_freq = self._maybe_infer_freq(df, freq)
        season_length = self._maybe_get_seasonality(inferred_freq)
        fcst_df = run_statsforecast_model(
            model=_SeasonalNaive(
                season_length=season_length,
                alias=self.alias,
            ),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
        )
        return fcst_df


class Theta(Forecaster):
    """
    Theta model for univariate time series forecasting.
    """

    supported_targets = frozenset({"mean"})

    def __init__(
        self,
        season_length: int | None = None,
        alias: str = "Theta",
    ):
        """
        Args:
            season_length (int, optional): Number of observations per unit of time.
                If None, it will be inferred automatically using
                [`get_seasonality`][timecopilot.models.utils.forecaster.get_seasonality].
            alias (str): Custom name of the model.
        """
        self.season_length = season_length
        self.alias = alias

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        inferred_freq = self._maybe_infer_freq(df, freq)
        season_length = self._maybe_get_seasonality(inferred_freq)
        fcst_df = run_statsforecast_model(
            model=_Theta(
                season_length=season_length,
                alias=self.alias,
            ),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
        )
        return fcst_df


class MSTL(Forecaster):
    """Seasonal adjustment, then a model of the adjusted series
    (statsforecast MSTL; Bandara, Hyndman and Bergmeir, 2021).

    In each fit, STL (Cleveland et al., 1990; LOESS) splits the series into
    seasonal components and the rest, on the data of that fit only; AutoETS
    forecasts the seasonally adjusted series and the last season of each
    seasonal component is added back. This is the deseasonalization step of
    forecasting practice, learned in each window like any fit. It needs a
    seasonal series (season length of at least 2).
    """

    supported_targets = frozenset({"mean"})
    seasonal_only = True
    preprocessing = (
        "seasonal adjustment of y (STL, statsforecast MSTL), learned in each "
        "fit; the last season of each seasonal component is added back to the "
        "forecasts"
    )

    def __init__(self, season_length: int | None = None, alias: str = "MSTL"):
        """
        Args:
            season_length (int, optional): Number of observations per unit of
                time. If None, it is inferred from the frequency.
            alias (str): Custom name of the model.
        """
        self.season_length = season_length
        self.alias = alias

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Point forecasts and, optionally, intervals or quantiles of each
        series (see `AutoETS.forecast` for the arguments)."""
        inferred_freq = self._maybe_infer_freq(df, freq)
        season_length = self._maybe_get_seasonality(inferred_freq)
        if season_length < 2:
            raise ValueError(f"{self.alias} needs a seasonal series.")
        return run_statsforecast_model(
            model=_MSTL(season_length=season_length, alias=self.alias),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
        )


class ZeroModel(Forecaster):
    """
    ZeroModel model for univariate time series forecasting.
    """

    supported_targets = frozenset({"mean"})

    def __init__(
        self,
        alias: str = "ZeroModel",
        prediction_intervals: ConformalIntervals | None = None,
    ):
        """
        Args:
            alias (str): Custom name of the model.
            prediction_intervals (ConformalIntervals, optional): Information to
                compute conformal prediction intervals.
        """
        self.alias = alias
        self.prediction_intervals = prediction_intervals

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, prediction
        intervals or quantile forecasts. The input DataFrame can contain one
        or multiple time series in stacked (long) format.

        Args:
            df (pd.DataFrame):
                DataFrame containing the time series to forecast. It must
                include as columns:

                    - "unique_id": an ID column to distinguish multiple series.
                    - "ds": a time column indicating timestamps or periods.
                    - "y": a target column with the observed values.

            h (int):
                Forecast horizon specifying how many future steps to predict.
            freq (str, optional):
                Frequency of the time series (e.g. "D" for daily, "M" for
                monthly). See [Pandas frequency aliases](https://pandas.pydata.org/
                pandas-docs/stable/user_guide/timeseries.html#offset-aliases) for
                valid values. If not provided, the frequency will be inferred
                from the data.
            level (list[int | float], optional):
                Confidence levels for prediction intervals, expressed as
                percentages (e.g. [80, 95]). If provided, the returned
                DataFrame will include lower and upper interval columns for
                each specified level.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - prediction intervals if `level` is specified.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        inferred_freq = self._maybe_infer_freq(df, freq)
        fcst_df = run_statsforecast_model(
            model=_ZeroModel(
                alias=self.alias,
            ),
            df=df,
            h=h,
            freq=inferred_freq,
            level=level,
            quantiles=quantiles,
        )
        return fcst_df


class FixedSpecification(Forecaster):
    """A statsforecast model whose specification is set: what an Auto model
    becomes once it has chosen (see `Forecaster.fixed_specification`). It
    only re-estimates the coefficients at each fit."""

    def __init__(self, model: StatsForecastModel, specification: dict):
        self.model = model
        self.alias = model.alias  # type: ignore[attr-defined]  # see above
        self.specification = specification
        """What was chosen (e.g. {"order": (1, 1, 1), ...}), for the report."""
        # the tag says what supports_native_futr_exog says: a wrapper (BoxCox,
        # Interpolated) copies the tag of the model it wraps
        self.exogenous = isinstance(model, _ARIMA)

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
        X_df: pd.DataFrame | None = None,
        futr_exog_list: list[str] | None = None,
    ) -> pd.DataFrame:
        freq = self._maybe_infer_freq(df, freq)
        df, X_df = _with_exog(df, X_df, futr_exog_list)
        return run_statsforecast_model(
            self.model, df, h, freq, level, quantiles, X_df=X_df
        )


class AutoARIMAVol(LogVarianceForecaster):
    """AutoARIMA on log(r**2), for the variance target.

    Box-Jenkins scheme: AutoARIMA identifies the order once, on the days
    before the first forecast; the window of each day is then re-estimated
    with that order (statsforecast ARIMA), instead of a new order search for
    each day. The order chosen is kept in `selected_order_`.
    """

    supported_targets = frozenset({"variance"})
    optional = False

    def __init__(self, alias: str = "AutoARIMAVol", context: int = 1024, **kwargs):
        super().__init__(AutoARIMA(**kwargs), alias, context)

    def _daily_model(self, z: np.ndarray) -> FixedSpecification:
        fixed = self.base.fixed_specification(z[-self.context :], "D")
        self.selected_order_ = fixed.specification
        return fixed


class AutoETSVol(LogVarianceForecaster):
    """AutoETS on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})
    optional = False

    def __init__(self, alias: str = "AutoETSVol", context: int = 1024, **kwargs):
        super().__init__(AutoETS(**kwargs), alias, context)


class AutoCESVol(LogVarianceForecaster):
    """AutoCES on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})
    optional = False

    def __init__(self, alias: str = "AutoCESVol", context: int = 1024, **kwargs):
        super().__init__(AutoCES(**kwargs), alias, context)


class ThetaVol(LogVarianceForecaster):
    """Theta on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})
    optional = False

    def __init__(self, alias: str = "ThetaVol", context: int = 1024, **kwargs):
        super().__init__(Theta(**kwargs), alias, context)


class DynamicOptimizedThetaVol(LogVarianceForecaster):
    """DynamicOptimizedTheta on log(r**2), for the variance target."""

    supported_targets = frozenset({"variance"})
    optional = False

    def __init__(
        self, alias: str = "DynamicOptimizedThetaVol", context: int = 1024, **kwargs
    ):
        super().__init__(DynamicOptimizedTheta(**kwargs), alias, context)
