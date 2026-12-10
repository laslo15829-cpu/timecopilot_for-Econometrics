import inspect

import pytest

import timecopilot.models as stat_ml_neural
import timecopilot.models.foundation as foundation
from timecopilot.models.adapters.sktime import SKTimeAdapter
from timecopilot.models.ensembles.median import MedianEnsemble
from timecopilot.models.prophet import Prophet
from timecopilot.models.utils.forecaster import Forecaster, VolatilityForecaster

MODEL_CLASSES = [
    getattr(module, name)
    for module in (stat_ml_neural, foundation)
    for name in module.__all__
    if inspect.isclass(getattr(module, name))
    and issubclass(getattr(module, name), Forecaster)
] + [Prophet, SKTimeAdapter, MedianEnsemble]


def test_base_forecaster_defaults_to_mean():
    assert Forecaster.supported_targets == frozenset({"mean"})


@pytest.mark.parametrize("model_cls", MODEL_CLASSES, ids=lambda c: c.__name__)
def test_model_declares_its_target(model_cls):
    # Written in each class: "variance" for the variance models (the ...Vol
    # wrappers of the foundation models), "mean" for all the others.
    assert "supported_targets" in vars(model_cls)
    variance = issubclass(model_cls, VolatilityForecaster)
    expected = frozenset({"variance"}) if variance else frozenset({"mean"})
    assert model_cls.supported_targets == expected
