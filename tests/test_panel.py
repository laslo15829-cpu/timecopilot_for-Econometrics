import numpy as np
import pandas as pd
import pytest
from linearmodels.panel import PanelOLS

from timecopilot import Design
from timecopilot.evaluation import estimation
from timecopilot.models.panel import PanelFE


def _panel(n_units=20, n_dates=15, seed=0):
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2000-01-01", periods=n_dates, freq="YS")
    df = pd.DataFrame(
        {
            "unique_id": np.repeat([f"u{i}" for i in range(n_units)], n_dates),
            "ds": np.tile(ds, n_units),
        }
    )
    a = np.repeat(rng.normal(size=n_units), n_dates)
    df["x"] = rng.normal(size=len(df)) + a
    df["y"] = 2 * df["x"] + a + rng.normal(size=len(df))
    return df


def test_panel_fe_matches_linearmodels_with_clustered_errors():
    df = _panel()
    table = PanelFE().estimate(df, h=1, design=Design())
    d = df.set_index(["unique_id", "ds"])
    ref = PanelOLS(d["y"], d[["x"]], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    coef = table[(table["term"] == "x") & (table["kind"] == "coefficient")].iloc[0]
    assert coef["estimate"] == pytest.approx(ref.params["x"])
    assert coef["std_error"] == pytest.approx(ref.std_errors["x"])
    stat = dict(zip(table["term"], table["estimate"], strict=True))
    assert stat["r2_within"] == pytest.approx(ref.rsquared_within)
    assert stat["n_clusters"] == 20
    # 20 clusters < 50: the wild bootstrap p-value is given, and Driscoll-Kraay
    assert {"x: wild_bootstrap", "x: driscoll_kraay", "poolability"} <= set(
        table["term"]
    )


def test_panel_residual_tests_skip_the_time_order_and_the_table_has_units():
    df = _panel()
    table, notes, residuals = estimation.estimate_models(df, 1, "YS", [PanelFE()])
    diag = set(table.loc[table["kind"] == "diagnostic", "term"])
    assert "breusch_pagan" in diag and "jarque_bera" in diag
    assert "ljungbox" not in diag and "durbin_watson" not in diag
    acad = estimation.academic_table(table, df)
    assert acad.loc["Units", "PanelFE"] == "20"
    assert acad.loc["Standard errors", "PanelFE"] == "Clustered"


def test_panel_fe_does_not_forecast_and_needs_regressors():
    with pytest.raises(ValueError):
        PanelFE().forecast(_panel(), h=1)
    with pytest.raises(ValueError):
        PanelFE().estimate(_panel().drop(columns="x"), h=1)
