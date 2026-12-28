import os
from typing import ClassVar

import numpy as np
import optuna
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.auto import (
    AutoDeepAR as _AutoDeepAR,
)
from neuralforecast.auto import (
    AutoNBEATS as _AutoNBEATS,
)
from neuralforecast.auto import (
    AutoNHITS as _AutoNHITS,
)
from neuralforecast.auto import (
    AutoPatchTST as _AutoPatchTST,
)
from neuralforecast.auto import (
    AutoTFT as _AutoTFT,
)
from neuralforecast.common._base_model import BaseModel as NeuralForecastModel
from neuralforecast.losses.pytorch import MAE, MSE, MQLoss
from ray import tune

from .utils.forecaster import LogVarianceForecaster, QuantileConverter, SearchOnce

os.environ["NIXTLA_ID_AS_COL"] = "true"

SEARCH_SEED = 0
"""Seed of the hyperparameter search in `forecast` (reproducible forecasts)."""


def best_config(auto) -> dict:
    """Best configuration found by a fitted neuralforecast Auto model, read as
    BaseAuto.fit reads it before its final fit."""
    if auto.backend == "ray":
        return auto.results.get_best_result().config
    return auto.results.best_trial.user_attrs["ALL_PARAMS"]


def run_neuralforecast_model(
    model: NeuralForecastModel,
    df: pd.DataFrame,
    freq: str,
    alias: str,
    qc: QuantileConverter,
    found: dict | None = None,
) -> pd.DataFrame:
    """`found`: the search shared by the windows of a cross-validation (see
    SearchOnce); None: a search on `df`."""
    if getattr(model, "backend", None) == "optuna":
        # the same search on the same data, as mlforecast does
        model.search_alg = optuna.samplers.TPESampler(seed=SEARCH_SEED)
    if found:
        model = found["class"](**found["config"] | {"alias": alias})
    nf = NeuralForecast(
        models=[model],
        freq=freq,
    )
    nf.fit(df=df)
    if found == {}:
        fitted = nf.models[0]  # the fitted copy kept by NeuralForecast
        found.update({"class": fitted.cls_model, "config": best_config(fitted)})
    fcst_df = nf.predict()
    median_col = f"{alias}-median"
    if median_col in fcst_df.columns:
        fcst_df = fcst_df.rename(columns={median_col: alias})
    fcst_df = qc.maybe_convert_level_to_quantiles(fcst_df, [alias])
    return fcst_df


class AutoNeural(SearchOnce):
    """Shared part of the neuralforecast Auto models of the level."""

    num_samples: int
    overrides: dict | None = None
    """Ray Tune entries that replace those of neuralforecast's default search
    space in `forecast` (None: that space as it is)."""
    small: ClassVar[dict] = {}
    """Entries of a small network, for `quick`."""

    def quick(self) -> "AutoNeural":
        """This model with a short search, to be compared within the time
        budget of the agent: 3 trials of 200 or 300 steps of a small network.
        The search of neuralforecast (10 trials of 500 to 2,000 steps) alone
        takes the 7 minutes of the budget on a CPU."""
        self.num_samples = 3
        self.overrides = {"max_steps": tune.choice([200, 300]), **self.small}
        return self


class AutoNHITS(AutoNeural):
    """AutoNHITS forecaster using NeuralForecast.

    Notes:
        - Quantile forecasts are supported via `quantiles`. `level` is not
            supported; use `quantiles` instead.
        - AutoNHITS requires a minimum length for some frequencies.
    """

    supported_targets = frozenset({"mean"})

    optional = True
    small = {"mlp_units": tune.choice([3 * [[64, 64]], 3 * [[128, 128]]])}

    def __init__(
        self,
        alias: str = "AutoNHITS",
        num_samples: int = 10,
        backend: str = "optuna",
        config: dict | None = None,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.backend = backend
        self.config = config

    def auto_model(self, h: int, loss, overrides: dict | None = None) -> _AutoNHITS:
        """The neuralforecast AutoNHITS, with this wrapper's search settings.

        Args:
            h (int): Forecast horizon.
            loss: neuralforecast loss used to train.
            overrides (dict, optional): Ray Tune entries that replace those of
                the default search space (ignored when `config` is given).
        """
        if self.config is None:
            config = _AutoNHITS.get_default_config(h=h, backend="ray")
            config["scaler_type"] = tune.choice(["robust"])
            config.update(overrides or {})
        else:
            config = self.config

        if self.backend == "optuna":
            config = _AutoNHITS._ray_config_to_optuna(config)
        return _AutoNHITS(
            h=h,
            loss=loss,
            alias=self.alias,
            num_samples=self.num_samples,
            backend=self.backend,
            config=config,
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
                Not supported for AutoNHITS. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the model is trained with
                [`MQLoss`](https://nixtla.github.io/neuralforecast/losses.pytorch.html)
                and the output DataFrame will contain additional columns named
                in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        if level is not None and quantiles is not None:
            raise ValueError(
                "You must not provide both `level` and `quantiles` simultaneously."
            )
        if level is not None:
            raise ValueError(
                "Level is not supported for AutoNHITS. Please use `quantiles` instead."
            )

        inferred_freq = self._maybe_infer_freq(df, freq)
        qc = QuantileConverter(level=None, quantiles=quantiles)
        loss = MQLoss(level=qc.level) if qc.level is not None else MAE()
        fcst_df = run_neuralforecast_model(
            model=self.auto_model(h, loss, self.overrides),
            df=df,
            freq=inferred_freq,
            alias=self.alias,
            qc=qc,
            found=self.found_,
        )
        return fcst_df


class AutoTFT(AutoNeural):
    """AutoTFT forecaster using NeuralForecast.

    Notes:
        - Quantile forecasts are supported via `quantiles`. `level` is not
            supported; use `quantiles` instead.
        - AutoTFT requires a minimum length for some frequencies.
    """

    supported_targets = frozenset({"mean"})

    optional = True
    small = {
        "hidden_size": tune.choice([32, 64]),
        "windows_batch_size": tune.choice([128]),
    }

    def __init__(
        self,
        alias: str = "AutoTFT",
        num_samples: int = 10,
        backend: str = "optuna",
        config: dict | None = None,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.backend = backend
        self.config = config

    def auto_model(self, h: int, loss, overrides: dict | None = None) -> _AutoTFT:
        """The neuralforecast AutoTFT, with this wrapper's search settings.

        Args:
            h (int): Forecast horizon.
            loss: neuralforecast loss used to train.
            overrides (dict, optional): Ray Tune entries that replace those of
                the default search space (ignored when `config` is given).
        """
        if self.config is None:
            config = _AutoTFT.get_default_config(h=h, backend="ray")
            config["scaler_type"] = tune.choice(["robust"])
            config.update(overrides or {})
        else:
            config = self.config
        if self.backend == "optuna":
            config = _AutoTFT._ray_config_to_optuna(config)
        return _AutoTFT(
            h=h,
            loss=loss,
            alias=self.alias,
            num_samples=self.num_samples,
            backend=self.backend,
            config=config,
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
                Not supported for AutoTFT. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the model is trained with
                [`MQLoss`](https://nixtla.github.io/neuralforecast/losses.pytorch.html)
                and the output DataFrame will contain additional columns named
                in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        if level is not None and quantiles is not None:
            raise ValueError(
                "You must not provide both `level` and `quantiles` simultaneously."
            )
        if level is not None:
            raise ValueError(
                "Level is not supported for AutoTFT. Please use `quantiles` instead."
            )

        inferred_freq = self._maybe_infer_freq(df, freq)
        qc = QuantileConverter(level=None, quantiles=quantiles)
        loss = MQLoss(level=qc.level) if qc.level is not None else MAE()
        fcst_df = run_neuralforecast_model(
            model=self.auto_model(h, loss, self.overrides),
            df=df,
            freq=inferred_freq,
            alias=self.alias,
            qc=qc,
            found=self.found_,
        )
        return fcst_df


class AutoNBEATS(AutoNeural):
    """AutoNBEATS forecaster using NeuralForecast.

    Notes:
        - Quantile forecasts are supported via `quantiles`. `level` is not
            supported; use `quantiles` instead.
        - AutoNBEATS requires a minimum length for some frequencies.
    """

    supported_targets = frozenset({"mean"})

    optional = True
    small = {"mlp_units": tune.choice([3 * [[64, 64]], 3 * [[128, 128]]])}

    def __init__(
        self,
        alias: str = "AutoNBEATS",
        num_samples: int = 10,
        backend: str = "optuna",
        config: dict | None = None,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.backend = backend
        self.config = config

    def auto_model(self, h: int, loss, overrides: dict | None = None) -> _AutoNBEATS:
        """The neuralforecast AutoNBEATS, with this wrapper's search settings.

        Args:
            h (int): Forecast horizon.
            loss: neuralforecast loss used to train.
            overrides (dict, optional): Ray Tune entries that replace those of
                the default search space (ignored when `config` is given).
        """
        if self.config is None:
            config = _AutoNBEATS.get_default_config(h=h, backend="ray")
            config["scaler_type"] = tune.choice(["robust"])
            config.update(overrides or {})
            if h == 1:
                config["stack_types"] = ["identity"]
        else:
            config = self.config
        if self.backend == "optuna":
            config = _AutoNBEATS._ray_config_to_optuna(config)
        return _AutoNBEATS(
            h=h,
            loss=loss,
            alias=self.alias,
            num_samples=self.num_samples,
            backend=self.backend,
            config=config,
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
                Not supported for AutoNBEATS. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the model is trained with
                [`MQLoss`](https://nixtla.github.io/neuralforecast/losses.pytorch.html)
                and the output DataFrame will contain additional columns named
                in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        if level is not None and quantiles is not None:
            raise ValueError(
                "You must not provide both `level` and `quantiles` simultaneously."
            )
        if level is not None:
            raise ValueError(
                "Level is not supported for AutoNBEATS. Please use `quantiles` instead."
            )

        inferred_freq = self._maybe_infer_freq(df, freq)
        qc = QuantileConverter(level=None, quantiles=quantiles)
        loss = MQLoss(level=qc.level) if qc.level is not None else MAE()
        fcst_df = run_neuralforecast_model(
            model=self.auto_model(h, loss, self.overrides),
            df=df,
            freq=inferred_freq,
            alias=self.alias,
            qc=qc,
            found=self.found_,
        )
        return fcst_df


class AutoDeepAR(AutoNeural):
    """AutoDeepAR forecaster using NeuralForecast.

    Notes:
        - Quantile forecasts are supported via `quantiles`. `level` is not
            supported; use `quantiles` instead.
        - AutoDeepAR requires a minimum length for some frequencies.
    """

    supported_targets = frozenset({"mean"})

    optional = True
    small = {
        "lstm_hidden_size": tune.choice([32, 64]),
        "lstm_n_layers": tune.choice([1, 2]),
        "windows_batch_size": tune.choice([64]),
    }

    def __init__(
        self,
        alias: str = "AutoDeepAR",
        num_samples: int = 10,
        backend: str = "optuna",
        config: dict | None = None,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.backend = backend
        self.config = config

    def auto_model(self, h: int, loss, overrides: dict | None = None) -> _AutoDeepAR:
        """The neuralforecast AutoDeepAR, with this wrapper's search settings.

        Args:
            h (int): Forecast horizon.
            loss: neuralforecast loss used to train.
            overrides (dict, optional): Ray Tune entries that replace those of
                the default search space (ignored when `config` is given).
        """
        if self.config is None:
            config = _AutoDeepAR.get_default_config(h=h, backend="ray")
            config["scaler_type"] = tune.choice(["robust"])
            config.update(overrides or {})
        else:
            config = self.config
        if self.backend == "optuna":
            config = _AutoDeepAR._ray_config_to_optuna(config)
        return _AutoDeepAR(
            h=h,
            loss=loss,
            alias=self.alias,
            num_samples=self.num_samples,
            backend=self.backend,
            config=config,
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
                Not supported for AutoDeepAR. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the model is trained with
                [`MQLoss`](https://nixtla.github.io/neuralforecast/losses.pytorch.html)
                and the output DataFrame will contain additional columns named
                in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        if level is not None and quantiles is not None:
            raise ValueError(
                "You must not provide both `level` and `quantiles` simultaneously."
            )
        if level is not None:
            raise ValueError(
                "Level is not supported for AutoDeepAR. Please use `quantiles` instead."
            )

        inferred_freq = self._maybe_infer_freq(df, freq)
        qc = QuantileConverter(level=None, quantiles=quantiles)
        loss = MQLoss(level=qc.level) if qc.level is not None else MAE()
        fcst_df = run_neuralforecast_model(
            model=self.auto_model(h, loss, self.overrides),
            df=df,
            freq=inferred_freq,
            alias=self.alias,
            qc=qc,
            found=self.found_,
        )
        return fcst_df


class AutoPatchTST(AutoNeural):
    """AutoPatchTST forecaster using NeuralForecast.

    Notes:
        - Quantile forecasts are supported via `quantiles`. `level` is not
            supported; use `quantiles` instead.
        - AutoPatchTST requires a minimum length for some frequencies.
    """

    supported_targets = frozenset({"mean"})

    optional = True
    small = {"hidden_size": tune.choice([16, 64])}

    def __init__(
        self,
        alias: str = "AutoPatchTST",
        num_samples: int = 10,
        backend: str = "optuna",
        config: dict | None = None,
    ):
        self.alias = alias
        self.num_samples = num_samples
        self.backend = backend
        self.config = config

    def auto_model(self, h: int, loss, overrides: dict | None = None) -> _AutoPatchTST:
        """The neuralforecast AutoPatchTST, with this wrapper's search settings.

        Args:
            h (int): Forecast horizon.
            loss: neuralforecast loss used to train.
            overrides (dict, optional): Ray Tune entries that replace those of
                the default search space (ignored when `config` is given).
        """
        if self.config is None:
            config = _AutoPatchTST.get_default_config(h=h, backend="ray")
            config["scaler_type"] = tune.choice(["robust"])
            config.update(overrides or {})
        else:
            config = self.config
        if self.backend == "optuna":
            config = _AutoPatchTST._ray_config_to_optuna(config)
        return _AutoPatchTST(
            h=h,
            loss=loss,
            alias=self.alias,
            num_samples=self.num_samples,
            backend=self.backend,
            config=config,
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
                Not supported for AutoPatchTST. Use `quantiles` instead.
            quantiles (list[float], optional):
                List of quantiles to forecast, expressed as floats between 0
                and 1. Should not be used simultaneously with `level`. When
                provided, the model is trained with
                [`MQLoss`](https://nixtla.github.io/neuralforecast/losses.pytorch.html)
                and the output DataFrame will contain additional columns named
                in the format "model-q-{percentile}", where {percentile}
                = 100 × quantile value.

        Returns:
            pd.DataFrame:
                DataFrame containing forecast results. Includes:

                    - point forecasts for each timestamp and series.
                    - quantile forecasts if `quantiles` is specified.

                For multi-series data, the output retains the same unique
                identifiers as the input DataFrame.
        """
        if level is not None and quantiles is not None:
            raise ValueError(
                "You must not provide both `level` and `quantiles` simultaneously."
            )
        if level is not None:
            raise ValueError(
                "Level is not supported for AutoPatchTST. "
                "Please use `quantiles` instead."
            )

        inferred_freq = self._maybe_infer_freq(df, freq)
        qc = QuantileConverter(level=None, quantiles=quantiles)
        loss = MQLoss(level=qc.level) if qc.level is not None else MAE()
        fcst_df = run_neuralforecast_model(
            model=self.auto_model(h, loss, self.overrides),
            df=df,
            freq=inferred_freq,
            alias=self.alias,
            qc=qc,
            found=self.found_,
        )
        return fcst_df


class AutoNeuralVol(LogVarianceForecaster):
    """Shared part of the neuralforecast Auto models on log(r**2).

    Global models: in the one-day-ahead comparison, the hyperparameters are
    searched once by the Auto model on the days before the first forecast,
    then NeuralForecast.cross_validation re-estimates the model with the best
    configuration every `refit_every` days. neuralforecast trains on all the
    values before each re-estimation (the window grows by one day per
    forecast), starting from `context` days.

    The default search spaces of neuralforecast are built from the horizon:
    with h=1 they look back 1 to 5 days only, and the search scores each
    trial on a single validation day. For daily volatility, `vol_search`
    replaces those entries (unless the wrapper was given its own `config`),
    each trial is scored on the last `validation_days` days, and training
    stops early when the loss on those days stops improving.
    """

    supported_targets = frozenset({"variance"})
    batch_one_step = False

    validation_days: ClassVar[int] = 66
    """Days held out to score each trial and to stop training early: three
    months of trading days, the longest look-back of the HAR model."""

    regularization: ClassVar[dict] = {}
    """Ray Tune entries of each model that limit overfitting (dropout, size
    of the layers), added to `vol_search`."""

    @classmethod
    def vol_search(cls) -> dict:
        """Ray Tune entries for daily volatility on log(r**2).

        - input_size: one, two or three months of trading days (22, 44, 66),
          the monthly component of the HAR model (Corsi, 2009);
        - learning_rate: Adam's usual range, 1e-4 to 1e-2;
        - max_steps: 100 to 300 training steps. One series of about a
          thousand days fits in one batch, so each step is a full pass;
        - val_check_steps and early_stop_patience_steps: the loss on the
          validation days is checked every 10 steps, and training stops
          after 3 checks without improvement (neuralforecast's early
          stopping);
        - `regularization`: dropout and smaller layers, since log(r**2) is
          mostly noise (variance about 4.93, that of log chi2(1)) and the
          default networks, with millions of parameters, learn it by heart.
        """
        return {
            "input_size": tune.choice([22, 44, 66]),
            "learning_rate": tune.loguniform(1e-4, 1e-2),
            "max_steps": tune.choice([100, 200, 300]),
            "val_check_steps": 10,
            "early_stop_patience_steps": 3,
            **cls.regularization,
        }

    def _refit_forecasts(
        self, df: pd.DataFrame, n_windows: int, input_size: int
    ) -> np.ndarray:
        # MSE: the mean of log(r**2), the quantity whose level the smearing
        # (LogVarianceForecaster._smearing) turns into a variance.
        auto = self.base.auto_model(h=1, loss=MSE(), overrides=self.vol_search())
        search = NeuralForecast(models=[auto], freq="D")
        search.fit(df=df.iloc[:-n_windows], val_size=self.validation_days)
        fitted = search.models[0]  # the fitted copy kept by NeuralForecast
        model = fitted.cls_model(**best_config(fitted))
        cv = NeuralForecast(models=[model], freq="D").cross_validation(
            df=df,
            n_windows=n_windows,
            step_size=1,
            refit=self.refit_every,
            val_size=self.validation_days,
        )
        return cv.sort_values("ds")[str(model)].to_numpy()


class AutoNHITSVol(AutoNeuralVol):
    """AutoNHITS on log(r**2), for the variance target (see AutoNeuralVol)."""

    supported_targets = frozenset({"variance"})
    regularization = {
        "dropout_prob_theta": tune.choice([0.1, 0.3]),
        "mlp_units": tune.choice([3 * [[64, 64]], 3 * [[128, 128]]]),
    }

    def __init__(self, alias: str = "AutoNHITSVol", context: int = 1024, **kwargs):
        super().__init__(AutoNHITS(**kwargs), alias, context)


class AutoNBEATSVol(AutoNeuralVol):
    """AutoNBEATS on log(r**2), for the variance target (see AutoNeuralVol)."""

    supported_targets = frozenset({"variance"})
    # smaller layers only: NBEATS raises NotImplementedError on dropout
    regularization = {"mlp_units": tune.choice([3 * [[64, 64]], 3 * [[128, 128]]])}

    def __init__(self, alias: str = "AutoNBEATSVol", context: int = 1024, **kwargs):
        super().__init__(AutoNBEATS(**kwargs), alias, context)


class AutoTFTVol(AutoNeuralVol):
    """AutoTFT on log(r**2), for the variance target (see AutoNeuralVol)."""

    supported_targets = frozenset({"variance"})
    regularization = {
        "dropout": tune.choice([0.1, 0.3]),
        "hidden_size": tune.choice([32, 64]),
    }

    def __init__(self, alias: str = "AutoTFTVol", context: int = 1024, **kwargs):
        super().__init__(AutoTFT(**kwargs), alias, context)


class AutoDeepARVol(AutoNeuralVol):
    """AutoDeepAR on log(r**2), for the variance target (see AutoNeuralVol)."""

    supported_targets = frozenset({"variance"})
    regularization = {"lstm_dropout": tune.choice([0.1, 0.3])}

    def __init__(self, alias: str = "AutoDeepARVol", context: int = 1024, **kwargs):
        super().__init__(AutoDeepAR(**kwargs), alias, context)


class AutoPatchTSTVol(AutoNeuralVol):
    """AutoPatchTST on log(r**2), for the variance target (see AutoNeuralVol)."""

    supported_targets = frozenset({"variance"})
    regularization = {
        "dropout": tune.choice([0.2, 0.3]),
        "fc_dropout": tune.choice([0.2, 0.3]),
        "hidden_size": tune.choice([16, 64]),
    }

    def __init__(self, alias: str = "AutoPatchTSTVol", context: int = 1024, **kwargs):
        super().__init__(AutoPatchTST(**kwargs), alias, context)
