"""Helpers for the variance target: input check, risk measures, tests, plot."""

import numpy as np
import pandas as pd


def looks_like_prices(y) -> bool:
    """True when a series looks like prices rather than returns."""
    y = np.asarray(y, dtype=float)
    if len(y) < 3 or not (y > 0).all():
        return False
    return bool(np.corrcoef(y[:-1], y[1:])[0, 1] > 0.9)


def price_warning(df: pd.DataFrame) -> str:
    """Warning text naming the series that look like prices, or ""."""
    ids = [
        str(uid)
        for uid, series in df.groupby("unique_id")
        if looks_like_prices(series["y"])
    ]
    if not ids:
        return ""
    return (
        f"Series {', '.join(ids)} look like prices, not returns. The variance "
        "models expect returns, e.g. 100 * diff(log(price)). Tell the user."
    )
