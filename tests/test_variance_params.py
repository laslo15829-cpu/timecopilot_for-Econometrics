"""Search settings of the variance models: an ARIMA order chosen once."""

import numpy as np
import pytest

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
