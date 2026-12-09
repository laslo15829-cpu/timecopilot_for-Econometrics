import numpy as np
import pandas as pd
from arch.univariate import GARCH as GARCHVol
from arch.univariate import StudentsT, ZeroMean

from timecopilot.utils.volatility import looks_like_prices, price_warning


def _returns(n=1500, seed=0):
    sim = ZeroMean(volatility=GARCHVol(), distribution=StudentsT(seed=seed))
    return sim.simulate([0.05, 0.1, 0.85, 6], n)["data"].to_numpy()


def test_looks_like_prices():
    r = _returns()
    assert not looks_like_prices(r)
    assert looks_like_prices(100 * np.exp(np.cumsum(r / 100)))


def test_price_warning_names_the_series():
    r = _returns(300)
    df = pd.DataFrame(
        {
            "unique_id": ["S_RET"] * 300 + ["S_PX"] * 300,
            "ds": list(pd.bdate_range("2024-01-01", periods=300)) * 2,
            "y": np.r_[r, 100 * np.exp(np.cumsum(r / 100))],
        }
    )
    warning = price_warning(df)
    assert "S_PX" in warning and "S_RET" not in warning
