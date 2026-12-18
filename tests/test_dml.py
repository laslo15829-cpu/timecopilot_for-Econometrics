import numpy as np
import pandas as pd
import pytest

from timecopilot import Design
from timecopilot.models.panel import DoubleMLPLR, LinearDMLCATE

pytest.importorskip("doubleml", reason="DoubleML is installed on Python 3.12+ only")
pytest.importorskip("econml", reason="EconML is installed on Python 3.12+ only")


def _data(n_units=40, n_dates=15, seed=0):
    rng = np.random.default_rng(seed)
    n = n_units * n_dates
    c = rng.normal(size=(n, 3))
    m = rng.normal(size=n)
    d = c[:, 0] + 0.5 * c[:, 1] + rng.normal(size=n)
    y = (2 + m) * d + np.sin(c[:, 0]) + c[:, 2] + rng.normal(size=n)
    return pd.DataFrame(
        {
            "unique_id": np.repeat([f"u{i}" for i in range(n_units)], n_dates),
            "ds": np.tile(pd.date_range("2000", periods=n_dates, freq="YS"), n_units),
            "y": y,
            "d": d,
            "m": m,
            "c1": c[:, 0],
            "c2": c[:, 1],
            "c3": c[:, 2],
        }
    )


def test_dml_effect_and_its_sensitivity():
    table = DoubleMLPLR().estimate(_data(), h=1, design=Design(treatment="d"))
    rows = table.set_index("term")
    assert rows.loc["d", "estimate"] == pytest.approx(2, abs=0.3)
    assert 0 < rows.loc["robustness_value", "estimate"] < 1
    lower = rows.index[rows.index.str.startswith("effect_lower_if_confounder_like_")]
    assert len(lower) == 1
    # identical on a second run: forests and splits are seeded
    again = DoubleMLPLR().estimate(_data(), h=1, design=Design(treatment="d"))
    assert again["estimate"].tolist() == table["estimate"].tolist()


def test_cate_grows_with_the_moderator():
    design = Design(treatment="d", moderators=("m",))
    table = LinearDMLCATE().estimate(_data(), h=1, design=design)
    assert (table["kind"] == "cate").all() and len(table) == 3
    assert table["estimate"].is_monotonic_increasing
