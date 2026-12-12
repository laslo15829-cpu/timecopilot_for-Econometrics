import numpy as np
import pandas as pd

from timecopilot.models.stats import GARCH, SeasonalNaive
from timecopilot.models.utils.forecaster import Residuals


def _returns(n=600, seed=0):
    rng = np.random.default_rng(seed)
    ds = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"unique_id": "r", "ds": ds, "y": rng.standard_t(5, n)})


def test_arch_model_keeps_its_standardized_residuals():
    df = _returns()
    model = GARCH()
    model.forecast(df, h=1, freq="B")
    res = model.residuals()["r"]
    assert isinstance(res, Residuals)
    assert res.standardized
    assert res.values.shape == (len(df), 1)
    # standardized residuals have a variance close to one
    assert abs(np.nanvar(res.values) - 1) < 0.2


def test_model_without_in_sample_residuals_returns_empty():
    assert SeasonalNaive().residuals() == {}
