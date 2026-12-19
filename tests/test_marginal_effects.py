import numpy as np
import pandas as pd
import pytest

from timecopilot import Design
from timecopilot.models.panel import OLSX

pytest.importorskip(
    "marginaleffects", reason="marginaleffects is installed on Python 3.12+ only"
)


def _data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "unique_id": rng.integers(0, 25, n).astype(str),
            "ds": pd.Timestamp("2000-01-01"),
            "x": rng.normal(size=n),
            "w": rng.normal(size=n),
        }
    )
    df["y"] = 1 + 2 * df["x"] + 0.5 * df["w"] + 0.8 * df["x"] * df["w"]
    df["y"] += rng.normal(size=n)
    return df


def test_marginal_effects_follow_the_interaction():
    df = _data()
    table = OLSX().estimate(df, h=1, design=Design(interactions=(("x", "w"),)))
    marg = table[table["kind"] == "marginal"].set_index("term")["estimate"]
    coef = table[table["kind"] == "coefficient"].set_index("term")["estimate"]
    # AME of x = b_x + b_xw * mean(w)
    expected = coef["x"] + coef["x:w"] * df["w"].mean()
    assert marg["AME x"] == pytest.approx(expected, rel=1e-6)
    slopes = marg[marg.index.str.startswith("slope x | w=")]
    assert len(slopes) == 3 and slopes.is_monotonic_increasing  # b_xw > 0
