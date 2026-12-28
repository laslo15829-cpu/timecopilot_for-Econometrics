import copy
import os
from typing import ClassVar, cast

import numpy as np
import pandas as pd
from mlforecast.auto import (
    AutoCatboost as _AutoCatboost,
)
from mlforecast.auto import (
    AutoElasticNet as _AutoElasticNet,
)
from mlforecast.auto import (
    AutoLasso as _AutoLasso,
)
from mlforecast.auto import (
    AutoLightGBM as _AutoLightGBM,
)
from mlforecast.auto import (
    AutoLinearRegression as _AutoLinearRegression,
)
from mlforecast.auto import (
    AutoMLForecast,
)
from mlforecast.auto import (
    AutoRandomForest as _AutoRandomForest,
)
from mlforecast.auto import (
    AutoRidge as _AutoRidge,
)
from mlforecast.auto import (
    AutoXGBoost as _AutoXGBoost,
)
from mlforecast.lag_transforms import RollingMean
from mlforecast.utils import PredictionIntervals
from utilsforecast.losses import mse

from .utils.design import Design
from .utils.forecaster import (
    INFERENCE_COLUMNS,
    LogVarianceForecaster,
    QuantileConverter,
    SearchOnce,
    get_seasonality,
)

os.environ["NIXTLA_ID_AS_COL"] = "true"


def run_automlforecast_model(
    model,
    model_name: str,
    df: pd.DataFrame,
    h: int,
    freq: str,
    alias: str,
    num_samples: int,
    cv_n_windows: int,
    level: list[int | float] | None,
    quantiles: list[float] | None,
    found: dict | None = None,
) -> pd.DataFrame:
    """`found`: the search shared by the windows of a cross-validation (see
    SearchOnce); None: a search on `df`."""
    if level is not None and quantiles is not None:
        raise ValueError(
            "You must not provide both `level` and `quantiles` simultaneously."
        )
    if level is not None:
        raise ValueError(
            f"Level is not supported for {alias}. Please use `quantiles` instead."
        )
    qc = QuantileConverter(level=None, quantiles=quantiles)
    prediction_intervals = (
        PredictionIntervals(n_windows=cv_n_windows) if qc.level is not None else None
    )
    if found:
        mf = copy.deepcopy(found["model"])
        mf.fit(df, prediction_intervals=prediction_intervals)
    else:
        search = AutoMLForecast(
            models=[model],
            freq=freq,
            season_length=get_seasonality(freq),
            num_threads=-1,
        )
        search.fit(
            df=df,
            n_windows=cv_n_windows,
            h=h,
            num_samples=num_samples,
            prediction_intervals=prediction_intervals,
            # a trial that cannot run on a short series (long lags, CatBoost's
            # subsample) does not end the search
            optimize_kwargs={"catch": (Exception,)},
        )
        mf = search.models_[model_name]
        if found is not None:
            found["model"] = mf
    fcst_df = mf.predict(h=h, level=qc.level)
    fcst_df.columns = [c.replace(model_name, alias) for c in fcst_df.columns]
    fcst_df = qc.maybe_convert_level_to_quantiles(fcst_df, [alias])
    return fcst_df


IMPORTANCE_SEED = 0
"""Seed of the permutations of `AutoMLImportance.estimate` (reproducible
importances)."""


class AutoMLImportance(SearchOnce):
    """Base of the Auto ML models of the mean (mlforecast). These models have
    no standard errors; `estimate` gives instead the permutation importance of
    each feature (scikit-learn): how much the fit (R²) drops when the values
    of that feature are shuffled. It explains the model; it is not a test."""

    automl_class: ClassVar[type]
    """The mlforecast Auto model (AutoLightGBM, AutoRidge...)."""

    def estimate(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        design: Design | None = None,
    ) -> pd.DataFrame:
        """Permutation importance of each feature (lags, rolling means,
        calendar) of the model tuned and fitted on all the data of each
        series, on that same data: mean drop in R² (estimate) and its standard
        deviation over the permutations (std_error). The exogenous columns are
        not used (mlforecast's Auto models take none here)."""
        from sklearn.inspection import permutation_importance

        freq = self._maybe_infer_freq(df, freq)
        rows = []
        for uid, s in df.groupby("unique_id", sort=False):
            mf = AutoMLForecast(
                models=[self.automl_class()],
                freq=freq,
                season_length=get_seasonality(freq),
                num_threads=-1,
            )
            series = s[["unique_id", "ds", "y"]]
            mf.fit(
                df=series,
                n_windows=self.cv_n_windows,
                h=h,
                num_samples=self.num_samples,
            )
            name = self.automl_class.__name__
            fitted = mf.models_[name]
            # preprocess returns a DataFrame unless return_X_y=True (its
            # return type is the union of both).
            data = cast(pd.DataFrame, fitted.preprocess(series))
            features = [c for c in data.columns if c not in ("unique_id", "ds", "y")]
            result = permutation_importance(
                fitted.models_[name],
                data[features],
                data["y"],
                random_state=IMPORTANCE_SEED,
            )
            for k, feature in enumerate(features):
                rows.append(
                    (
                        uid,
                        feature,
                        float(result.importances_mean[k]),
                        float(result.importances_std[k]),
                        np.nan,
                        "importance",
                    )
                )
        return pd.DataFrame(rows, columns=INFERENCE_COLUMNS)


class AutoLGBM(AutoMLImportance):
    """AutoLGBM forecaster using AutoMLForecast with LightGBM.

    Notes:
        - Level is not supported. Use `quantiles` for probabilistic forecasts.
        - AutoLGBM requires a minimum length for some frequencies.
    """

    supported_targets = frozenset({"mean"})
    optional = True
    automl_class = _AutoLightGBM

    def __init__(
        self,
        alias: str = "AutoLGBM",
        num_samples: int = 10,
        cv_n_windows: int = 5,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.cv_n_windows = cv_n_windows

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, quantile
        forecasts. The input DataFrame can contain one or multiple time series
        in stacked (long) format.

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
                Not supported for AutoLGBM. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value. Prediction intervals are computed via
                conformal prediction using cross-validation residuals.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        freq = self._maybe_infer_freq(df, freq)
        return run_automlforecast_model(
            model=_AutoLightGBM(),
            model_name="AutoLightGBM",
            df=df,
            h=h,
            freq=freq,
            alias=self.alias,
            num_samples=self.num_samples,
            cv_n_windows=self.cv_n_windows,
            level=level,
            quantiles=quantiles,
            found=self.found_,
        )


class AutoLinearRegression(AutoMLImportance):
    """AutoLinearRegression forecaster using AutoMLForecast with LinearRegression.

    Notes:
        - Level is not supported. Use `quantiles` for probabilistic forecasts.
        - AutoLinearRegression requires a minimum length for some frequencies.
    """

    supported_targets = frozenset({"mean"})
    optional = True
    automl_class = _AutoLinearRegression

    def __init__(
        self,
        alias: str = "AutoLinearRegression",
        num_samples: int = 10,
        cv_n_windows: int = 5,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.cv_n_windows = cv_n_windows

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, quantile
        forecasts. The input DataFrame can contain one or multiple time series
        in stacked (long) format.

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
                Not supported for AutoLinearRegression. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value. Prediction intervals are computed via
                conformal prediction using cross-validation residuals.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        freq = self._maybe_infer_freq(df, freq)
        return run_automlforecast_model(
            model=_AutoLinearRegression(),
            model_name="AutoLinearRegression",
            df=df,
            h=h,
            freq=freq,
            alias=self.alias,
            num_samples=self.num_samples,
            cv_n_windows=self.cv_n_windows,
            level=level,
            quantiles=quantiles,
            found=self.found_,
        )


class AutoXGBoost(AutoMLImportance):
    """AutoXGBoost forecaster using AutoMLForecast with XGBoost.

    Notes:
        - Level is not supported. Use `quantiles` for probabilistic forecasts.
        - AutoXGBoost requires a minimum length for some frequencies.
        - Requires the `xgboost` package to be installed.
    """

    supported_targets = frozenset({"mean"})
    optional = True
    automl_class = _AutoXGBoost

    def __init__(
        self,
        alias: str = "AutoXGBoost",
        num_samples: int = 10,
        cv_n_windows: int = 5,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.cv_n_windows = cv_n_windows

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, quantile
        forecasts. The input DataFrame can contain one or multiple time series
        in stacked (long) format.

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
                Not supported for AutoXGBoost. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value. Prediction intervals are computed via
                conformal prediction using cross-validation residuals.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        freq = self._maybe_infer_freq(df, freq)
        return run_automlforecast_model(
            model=_AutoXGBoost(),
            model_name="AutoXGBoost",
            df=df,
            h=h,
            freq=freq,
            alias=self.alias,
            num_samples=self.num_samples,
            cv_n_windows=self.cv_n_windows,
            level=level,
            quantiles=quantiles,
            found=self.found_,
        )


class AutoRidge(AutoMLImportance):
    """AutoRidge forecaster using AutoMLForecast with Ridge regression.

    Notes:
        - Level is not supported. Use `quantiles` for probabilistic forecasts.
        - AutoRidge requires a minimum length for some frequencies.
    """

    supported_targets = frozenset({"mean"})
    optional = True
    automl_class = _AutoRidge

    def __init__(
        self,
        alias: str = "AutoRidge",
        num_samples: int = 10,
        cv_n_windows: int = 5,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.cv_n_windows = cv_n_windows

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, quantile
        forecasts. The input DataFrame can contain one or multiple time series
        in stacked (long) format.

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
                Not supported for AutoRidge. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value. Prediction intervals are computed via
                conformal prediction using cross-validation residuals.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        freq = self._maybe_infer_freq(df, freq)
        return run_automlforecast_model(
            model=_AutoRidge(),
            model_name="AutoRidge",
            df=df,
            h=h,
            freq=freq,
            alias=self.alias,
            num_samples=self.num_samples,
            cv_n_windows=self.cv_n_windows,
            level=level,
            quantiles=quantiles,
            found=self.found_,
        )


class AutoLasso(AutoMLImportance):
    """AutoLasso forecaster using AutoMLForecast with Lasso regression.

    Notes:
        - Level is not supported. Use `quantiles` for probabilistic forecasts.
        - AutoLasso requires a minimum length for some frequencies.
    """

    supported_targets = frozenset({"mean"})
    optional = True
    automl_class = _AutoLasso

    def __init__(
        self,
        alias: str = "AutoLasso",
        num_samples: int = 10,
        cv_n_windows: int = 5,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.cv_n_windows = cv_n_windows

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, quantile
        forecasts. The input DataFrame can contain one or multiple time series
        in stacked (long) format.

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
                Not supported for AutoLasso. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value. Prediction intervals are computed via
                conformal prediction using cross-validation residuals.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        freq = self._maybe_infer_freq(df, freq)
        return run_automlforecast_model(
            model=_AutoLasso(),
            model_name="AutoLasso",
            df=df,
            h=h,
            freq=freq,
            alias=self.alias,
            num_samples=self.num_samples,
            cv_n_windows=self.cv_n_windows,
            level=level,
            quantiles=quantiles,
            found=self.found_,
        )


class AutoElasticNet(AutoMLImportance):
    """AutoElasticNet forecaster using AutoMLForecast with ElasticNet.

    Notes:
        - Level is not supported. Use `quantiles` for probabilistic forecasts.
        - AutoElasticNet requires a minimum length for some frequencies.
    """

    supported_targets = frozenset({"mean"})
    optional = True
    automl_class = _AutoElasticNet

    def __init__(
        self,
        alias: str = "AutoElasticNet",
        num_samples: int = 10,
        cv_n_windows: int = 5,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.cv_n_windows = cv_n_windows

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, quantile
        forecasts. The input DataFrame can contain one or multiple time series
        in stacked (long) format.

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
                Not supported for AutoElasticNet. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value. Prediction intervals are computed via
                conformal prediction using cross-validation residuals.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        freq = self._maybe_infer_freq(df, freq)
        return run_automlforecast_model(
            model=_AutoElasticNet(),
            model_name="AutoElasticNet",
            df=df,
            h=h,
            freq=freq,
            alias=self.alias,
            num_samples=self.num_samples,
            cv_n_windows=self.cv_n_windows,
            level=level,
            quantiles=quantiles,
            found=self.found_,
        )


class AutoRandomForest(AutoMLImportance):
    """AutoRandomForest forecaster using AutoMLForecast with RandomForest.

    Notes:
        - Level is not supported. Use `quantiles` for probabilistic forecasts.
        - AutoRandomForest requires a minimum length for some frequencies.
    """

    supported_targets = frozenset({"mean"})
    optional = True
    automl_class = _AutoRandomForest

    def __init__(
        self,
        alias: str = "AutoRandomForest",
        num_samples: int = 10,
        cv_n_windows: int = 5,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.cv_n_windows = cv_n_windows

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, quantile
        forecasts. The input DataFrame can contain one or multiple time series
        in stacked (long) format.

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
                Not supported for AutoRandomForest. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value. Prediction intervals are computed via
                conformal prediction using cross-validation residuals.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        freq = self._maybe_infer_freq(df, freq)
        auto = _AutoRandomForest()
        auto.model.set_params(random_state=0)  # reproducible forecasts
        return run_automlforecast_model(
            model=auto,
            model_name="AutoRandomForest",
            df=df,
            h=h,
            freq=freq,
            alias=self.alias,
            num_samples=self.num_samples,
            cv_n_windows=self.cv_n_windows,
            level=level,
            quantiles=quantiles,
            found=self.found_,
        )


class AutoCatboost(AutoMLImportance):
    """AutoCatboost forecaster using AutoMLForecast with CatBoost.

    Notes:
        - Level is not supported. Use `quantiles` for probabilistic forecasts.
        - AutoCatboost requires a minimum length for some frequencies.
        - Requires the `catboost` package to be installed.
    """

    supported_targets = frozenset({"mean"})
    optional = True
    automl_class = _AutoCatboost

    def __init__(
        self,
        alias: str = "AutoCatboost",
        num_samples: int = 10,
        cv_n_windows: int = 5,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.cv_n_windows = cv_n_windows

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        freq: str | None = None,
        level: list[int | float] | None = None,
        quantiles: list[float] | None = None,
    ) -> pd.DataFrame:
        """Generate forecasts for time series data using the model.

        This method produces point forecasts and, optionally, quantile
        forecasts. The input DataFrame can contain one or multiple time series
        in stacked (long) format.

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
                Not supported for AutoCatboost. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the output DataFrame will contain additional columns
                named in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value. Prediction intervals are computed via
                conformal prediction using cross-validation residuals.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        freq = self._maybe_infer_freq(df, freq)
        return run_automlforecast_model(
            model=_AutoCatboost(),
            model_name="AutoCatboost",
            df=df,
            h=h,
            freq=freq,
            alias=self.alias,
            num_samples=self.num_samples,
            cv_n_windows=self.cv_n_windows,
            level=level,
            quantiles=quantiles,
            found=self.found_,
        )


def _mse_loss(df: pd.DataFrame, train_df: pd.DataFrame) -> float:  # noqa: ARG001
    """Score of a trial of AutoMLForecast: mean squared error on log(r**2),
    the loss the models are trained with (the default, SMAPE, divides by
    values of log(r**2) that cross zero)."""
    return float(mse(df, models=["model"])["model"].mean())


class AutoMLVol(LogVarianceForecaster):
    """Shared part of the mlforecast Auto models on log(r**2).

    Global models: in the one-day-ahead comparison, the hyperparameters are
    searched once by AutoMLForecast on the days before the first forecast,
    then MLForecast.cross_validation re-estimates the best model every
    `refit_every` days on a rolling window of fixed length.

    The features are those of the HAR model (`har_features`) instead of the
    default search of mlforecast, which is built for seasonal level series
    (weekday and month features, seasonal lags, differences). Each trial is
    scored by the squared error on log(r**2) over `validation_days` days,
    the loss the models are trained with (`loss_params`).
    """

    supported_targets = frozenset({"variance"})
    batch_one_step = False
    auto_model: ClassVar[type]
    """The mlforecast.auto model searched (e.g. AutoLightGBM)."""
    loss_params: ClassVar[dict] = {}
    """Hyperparameters that fix the squared-error loss, so that the model
    forecasts the mean of log(r**2), the quantity whose level the smearing
    (LogVarianceForecaster._smearing) turns into a variance. Empty when the
    model has no other loss in its search space."""

    validation_days: ClassVar[int] = 66
    """One-day-ahead forecasts on which each trial is scored (three months
    of trading days), from one fit per trial."""

    @staticmethod
    def har_features(trial) -> dict:
        """Features of the HAR model (Corsi, 2009) on log(r**2): the previous
        day and the means of the last 5 and 22 days (a week and a month of
        trading days). Passed as `init_config` to AutoMLForecast, so every
        trial uses them; no date feature and no target transform, since
        log(r**2) is neither seasonal nor trending."""
        return {
            "lags": [1],
            "lag_transforms": {
                1: [RollingMean(window_size=5), RollingMean(window_size=22)]
            },
        }

    def search_model(self):
        """The mlforecast Auto model, its search space with `loss_params`."""
        auto = self.auto_model()
        if self.loss_params:
            space = auto.config
            auto.config = lambda trial: {**space(trial), **self.loss_params}
        return auto

    def _refit_forecasts(
        self, df: pd.DataFrame, n_windows: int, input_size: int
    ) -> np.ndarray:
        name = self.auto_model.__name__
        search = AutoMLForecast(
            models={name: self.search_model()},
            freq="D",
            init_config=self.har_features,
            num_threads=-1,
        )
        search.fit(
            df=df.iloc[:-n_windows],
            n_windows=self.validation_days,
            h=1,
            num_samples=self.base.num_samples,
            loss=_mse_loss,
        )
        cv = search.models_[name].cross_validation(
            df=df,
            n_windows=n_windows,
            h=1,
            step_size=1,
            refit=self.refit_every,
            input_size=input_size,
        )
        return cv.sort_values("ds")[name].to_numpy()


class AutoLinearRegressionVol(AutoMLVol):
    """AutoLinearRegression on log(r**2), for the variance target (see AutoMLVol)."""

    supported_targets = frozenset({"variance"})
    auto_model = _AutoLinearRegression

    def __init__(
        self, alias: str = "AutoLinearRegressionVol", context: int = 1024, **kwargs
    ):
        super().__init__(AutoLinearRegression(**kwargs), alias, context)


class AutoRidgeVol(AutoMLVol):
    """AutoRidge on log(r**2), for the variance target (see AutoMLVol)."""

    supported_targets = frozenset({"variance"})
    auto_model = _AutoRidge

    def __init__(self, alias: str = "AutoRidgeVol", context: int = 1024, **kwargs):
        super().__init__(AutoRidge(**kwargs), alias, context)


class AutoLassoVol(AutoMLVol):
    """AutoLasso on log(r**2), for the variance target (see AutoMLVol)."""

    supported_targets = frozenset({"variance"})
    auto_model = _AutoLasso

    def __init__(self, alias: str = "AutoLassoVol", context: int = 1024, **kwargs):
        super().__init__(AutoLasso(**kwargs), alias, context)


class AutoElasticNetVol(AutoMLVol):
    """AutoElasticNet on log(r**2), for the variance target (see AutoMLVol)."""

    supported_targets = frozenset({"variance"})
    auto_model = _AutoElasticNet

    def __init__(self, alias: str = "AutoElasticNetVol", context: int = 1024, **kwargs):
        super().__init__(AutoElasticNet(**kwargs), alias, context)


class AutoLGBMVol(AutoMLVol):
    """AutoLGBM on log(r**2), for the variance target (see AutoMLVol)."""

    supported_targets = frozenset({"variance"})
    auto_model = _AutoLightGBM
    loss_params = {"objective": "l2"}

    def __init__(self, alias: str = "AutoLGBMVol", context: int = 1024, **kwargs):
        super().__init__(AutoLGBM(**kwargs), alias, context)


class AutoXGBoostVol(AutoMLVol):
    """AutoXGBoost on log(r**2), for the variance target (see AutoMLVol)."""

    supported_targets = frozenset({"variance"})
    auto_model = _AutoXGBoost

    def __init__(self, alias: str = "AutoXGBoostVol", context: int = 1024, **kwargs):
        super().__init__(AutoXGBoost(**kwargs), alias, context)


class AutoRandomForestVol(AutoMLVol):
    """AutoRandomForest on log(r**2), for the variance target (see AutoMLVol)."""

    supported_targets = frozenset({"variance"})
    auto_model = _AutoRandomForest
    loss_params = {"criterion": "squared_error"}

    def __init__(
        self, alias: str = "AutoRandomForestVol", context: int = 1024, **kwargs
    ):
        super().__init__(AutoRandomForest(**kwargs), alias, context)


class AutoCatboostVol(AutoMLVol):
    """AutoCatboost on log(r**2), for the variance target (see AutoMLVol)."""

    supported_targets = frozenset({"variance"})
    auto_model = _AutoCatboost

    def __init__(self, alias: str = "AutoCatboostVol", context: int = 1024, **kwargs):
        super().__init__(AutoCatboost(**kwargs), alias, context)
