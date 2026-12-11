"""Search settings of the variance models: an ARIMA order chosen once, HAR
features and squared-error loss for the ML models, daily look-backs for the
neural models."""

import inspect

import numpy as np
import optuna
import pytest
from mlforecast.lag_transforms import RollingMean
from neuralforecast.losses.pytorch import MSE

from timecopilot.models.ml import (
    AutoLGBMVol,
    AutoMLVol,
    AutoRandomForestVol,
    AutoRidgeVol,
    AutoXGBoostVol,
)
from timecopilot.models.neural import (
    AutoDeepARVol,
    AutoNBEATSVol,
    AutoNeuralVol,
    AutoNHITS,
    AutoNHITSVol,
    AutoPatchTSTVol,
    AutoTFTVol,
)
from timecopilot.models.stats import AutoARIMAVol


def _returns(n: int = 700) -> np.ndarray:
    """Simulated GARCH(1,1) returns, with a fixed seed."""
    rs = np.random.RandomState(0)
    y, var = np.empty(n), 0.02 / (1 - 0.08 - 0.9)
    for t in range(n):
        y[t] = np.sqrt(var) * rs.standard_normal()
        var = 0.02 + 0.08 * y[t] ** 2 + 0.9 * var
    return y


def test_arima_order_is_chosen_once(monkeypatch):
    y, n_test = _returns(), 50
    model = AutoARIMAVol()
    calls = []
    search = model.base.statsforecast_model

    def counted(season_length):
        calls.append(season_length)
        return search(season_length)

    monkeypatch.setattr(model.base, "statsforecast_model", counted)
    out, _ = model.one_step_variance(y, n_test)
    assert len(calls) == 1
    assert np.isfinite(out).all()
    order = model.selected_order_
    assert set(order) == {"order", "seasonal_order", "season_length"}


def test_arima_sees_no_later_day():
    y, n_test = _returns(), 50
    model = AutoARIMAVol()
    out, _ = model.one_step_variance(y, n_test)
    order = model.selected_order_
    later = y.copy()
    later[-n_test] *= 10  # first test day: not used to choose the order
    again, _ = model.one_step_variance(later, n_test)
    assert model.selected_order_ == order
    assert again[0] == pytest.approx(out[0])
    later = y.copy()
    later[-1] *= 10  # last day: used by no forecast
    again, _ = model.one_step_variance(later, n_test)
    np.testing.assert_allclose(again, out)


def test_ml_features_are_har():
    features = AutoMLVol.har_features(None)
    assert features["lags"] == [1]
    windows = [t.window_size for t in features["lag_transforms"][1]]
    assert all(isinstance(t, RollingMean) for t in features["lag_transforms"][1])
    assert windows == [5, 22]
    assert "date_features" not in features
    assert "target_transforms" not in features


@pytest.mark.parametrize(
    "cls, key, value",
    [
        (AutoLGBMVol, "objective", "l2"),
        (AutoRandomForestVol, "criterion", "squared_error"),
    ],
)
def test_ml_loss_is_squared_error(cls, key, value):
    trial = optuna.create_study().ask()
    assert cls().search_model().config(trial)[key] == value


@pytest.mark.parametrize("cls", [AutoRidgeVol, AutoXGBoostVol])
def test_ml_space_kept_without_loss_choice(cls):
    assert cls.loss_params == {}
    assert cls().search_model().config is cls.auto_model().config


def test_ml_refit_runs():
    out, _ = AutoRidgeVol(num_samples=2).one_step_variance(_returns(), 30)
    assert np.isfinite(out).all() and (out > 0).all()


def test_neural_search_is_daily():
    auto = AutoNHITS(backend="ray").auto_model(
        h=1, loss=MSE(), overrides=AutoNHITSVol.vol_search()
    )
    assert auto.config["input_size"].categories == [22, 44, 66]
    assert auto.config["learning_rate"].upper == pytest.approx(1e-2)
    assert max(auto.config["max_steps"].categories) <= 300
    assert auto.config["val_check_steps"] == 10
    assert auto.config["early_stop_patience_steps"] == 3
    assert min(auto.config["dropout_prob_theta"].categories) > 0


@pytest.mark.parametrize(
    "cls", [AutoNHITSVol, AutoNBEATSVol, AutoTFTVol, AutoDeepARVol, AutoPatchTSTVol]
)
def test_neural_regularization_names_exist(cls):
    params = inspect.signature(cls().base.auto_model(1, MSE()).cls_model).parameters
    assert cls.regularization
    assert set(cls.regularization) <= set(params)


def test_neural_user_config_wins():
    config = {"input_size": 7, "max_steps": 10}
    auto = AutoNHITS(backend="ray", config=config).auto_model(
        h=1, loss=MSE(), overrides=AutoNeuralVol.vol_search()
    )
    assert auto.config["input_size"] == 7
    assert "early_stop_patience_steps" not in auto.config
