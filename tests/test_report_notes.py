"""Notes written by the code under the results: an ETS without
coefficients, a variance parameter at its bound, the assumption of the DML
estimators."""

import numpy as np
import pandas as pd
import pytest
from arch import arch_model

from timecopilot.evaluation import estimation
from timecopilot.evaluation.measures import describe_fits
from timecopilot.models.panel import DoubleMLPLR, LinearDMLCATE
from timecopilot.models.stats import AutoETS, _arch_fit, _at_bound
from timecopilot.models.utils.design import Design


def _monthly(n=72):
    t = np.arange(n)
    y = 10 + 0.1 * t + 2 * np.sin(2 * np.pi * t / 12)
    y = y + np.random.default_rng(0).normal(0, 0.3, n)
    ds = pd.date_range("2018-01-01", periods=n, freq="MS")
    return pd.DataFrame({"unique_id": "a", "ds": ds, "y": y})


def test_autoets_writes_its_chosen_model_and_parameters():
    model = AutoETS(season_length=12)
    assert model.inference_text() == ""  # nothing forecast yet
    model.forecast(_monthly(), h=6, freq="MS")
    text = model.inference_text()
    assert text.startswith("a: AutoETS ETS(") and "alpha=" in text
    assert "AICc=" in text and "no standard errors" in text


def test_parameter_at_its_bound_is_flagged():
    y = np.random.default_rng(0).standard_t(5, 1000)
    model = arch_model(y, mean="Zero", vol="GARCH", p=1, o=1, q=1, power=1.0, dist="t")
    res = model.fit(disp="off")
    assert _at_bound(res) == ("beta[1]",)  # this series puts beta at 0
    spec = {"dist": "t", "vol": "GARCH", "power": 1.0}
    text = describe_fits({"s": _arch_fit(res, spec)})
    assert "at a bound of its space: beta[1]" in text
    inner = arch_model(y, mean="Zero", vol="GARCH", p=1, q=1).fit(disp="off")
    assert _at_bound(inner) == ()


def test_dml_estimators_state_their_assumption():
    pytest.importorskip("doubleml", reason="DoubleML is installed on Python 3.12+ only")
    pytest.importorskip("econml", reason="EconML is installed on Python 3.12+ only")
    rng = np.random.default_rng(0)
    n_units, n_dates = 20, 10
    n = n_units * n_dates
    w, m, c = rng.normal(size=(3, n))
    x = 0.5 * w + rng.normal(size=n)
    df = pd.DataFrame(
        {
            "unique_id": np.repeat([f"u{i}" for i in range(n_units)], n_dates),
            "ds": np.tile(pd.date_range("2000", periods=n_dates, freq="YS"), n_units),
            "y": (2 + 0.5 * m) * x + w + rng.normal(size=n),
            "x": x,
            "w": w,
            "m": m,
            "c": c,
        }
    )
    _, notes, _ = estimation.estimate_models(
        df,
        1,
        "YS",
        [DoubleMLPLR(), LinearDMLCATE()],
        Design(treatment="x", moderators=("m",)),
    )
    assert DoubleMLPLR.assumption in notes and LinearDMLCATE.assumption in notes
    assert "sensitivity bounds only cover" in DoubleMLPLR.assumption
