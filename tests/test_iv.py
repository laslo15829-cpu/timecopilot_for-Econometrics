import numpy as np
import pandas as pd
import pytest

from timecopilot import Design
from timecopilot.models.panel import IV2SLS


def _iv_panel(n_units=40, n_dates=15, seed=0):
    rng = np.random.default_rng(seed)
    n = n_units * n_dates
    u = rng.normal(size=n)  # unobserved shock: makes x endogenous
    z1, z2, w = rng.normal(size=(3, n))
    x = 0.6 * z1 + 0.4 * z2 + 0.8 * u + rng.normal(size=n)
    y = 2 * x + 0.5 * w + u + rng.normal(size=n)
    return pd.DataFrame(
        {
            "unique_id": np.repeat([f"u{i}" for i in range(n_units)], n_dates),
            "ds": np.tile(pd.date_range("2000", periods=n_dates, freq="YS"), n_units),
            "y": y,
            "x": x,
            "w": w,
            "z1": z1,
            "z2": z2,
        }
    )


def test_iv_recovers_the_effect_and_gives_its_diagnostics():
    design = Design(treatment="x", instruments=("z1", "z2"))
    table = IV2SLS().estimate(_iv_panel(), h=1, design=design)
    rows = table.set_index("term")
    assert rows.loc["x", "estimate"] == pytest.approx(2, abs=0.15)
    assert rows.loc["first_stage_f", "estimate"] > 10
    assert rows.loc["wu_hausman", "pvalue"] < 0.05  # x is endogenous
    assert rows.loc["anderson_rubin", "pvalue"] < 0.05  # effect is not zero
    assert {"wooldridge_overid", "sargan", "rank_cragg_donald"} <= set(rows.index)


def test_iv_needs_a_design():
    with pytest.raises(ValueError):
        IV2SLS().estimate(_iv_panel(), h=1)
