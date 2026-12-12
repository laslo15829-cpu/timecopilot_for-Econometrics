"""Fixes found by the Colab run of PR 11 (US macro data, Gemini)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX as SMSARIMAX
from statsmodels.tsa.vector_ar.vecm import VECM as SMVECM

from timecopilot.evaluation import mean, measures
from timecopilot.models.econometrics import (
    ARDL,
    VAR,
    VECM,
    _residuals,
    _var_lags,
    var_max_lags,
)
from timecopilot.models.prophet import Prophet
from timecopilot.models.stats import AutoCES
from timecopilot.utils.experiment_handler import (
    DatasetParams,
    ExperimentDataset,
    ExperimentDatasetParser,
)

sys.path.insert(0, str(Path(__file__).parent))


def _panel() -> pd.DataFrame:
    m = sm.datasets.macrodata.load_pandas().data
    ds = pd.period_range("1959Q1", periods=len(m), freq="Q").to_timestamp()
    return pd.concat(
        [
            pd.DataFrame({"unique_id": c, "ds": ds, "y": np.log(m[c])})
            for c in ("realgdp", "realcons", "realinv")
        ],
        ignore_index=True,
    )


def test_state_space_residuals_drop_the_diffuse_start():
    y = _panel().query("unique_id == 'realcons'")["y"].to_numpy()
    res = SMSARIMAX(y, order=(1, 1, 1)).fit(disp=False)
    raw = np.asarray(res.resid)
    assert res.loglikelihood_burn >= 1
    assert raw[0] == pytest.approx(y[0])  # a level, not a forecast error
    resid = _residuals(res)
    assert len(resid) == len(y) - res.loglikelihood_burn
    np.testing.assert_allclose(resid, raw[res.loglikelihood_burn :])


def test_vecm_terms_carry_the_statsmodels_names():
    model = VECM()
    table = model.estimate(_panel(), 1, "QS-OCT")
    spec = next(iter(model.fits_.values())).specification
    wide = _panel().pivot(index="ds", columns="unique_id", values="y")
    ref = SMVECM(wide, deterministic="co", **spec).fit()
    names = list(wide.columns)
    coef = table.set_index("term")["estimate"]
    for i, eq in enumerate(names):
        for j in range(ref.alpha.shape[1]):
            assert coef[f"{eq}: ec{j + 1}"] == pytest.approx(ref.alpha[i, j])
        for j in range(ref.gamma.shape[1]):
            term = f"{eq}: L{j // len(names) + 1}.{names[j % len(names)]}"
            assert coef[term] == pytest.approx(ref.gamma[i, j])
    assert not table["term"].str.contains(r"alpha\[|gamma\[").any()


def test_var_lag_search_stays_estimable_on_a_short_history():
    wide = _panel().pivot(index="ds", columns="unique_id", values="y").iloc[:11]
    assert var_max_lags(11, 3) == 1  # (11 - 3 - 1) // 4
    assert _var_lags(wide, None) == 1
    p, lags, _ = measures.granger_pvalue(wide.iloc[:, 0], wide.iloc[:, 1])
    assert 0 <= p <= 1 and lags >= 1


def test_var_anomalies_of_three_series_run():
    # Colab cell 7: the first fit of the anomaly windows holds 11 quarters
    ds = ExperimentDatasetParser._finalize_params(
        DatasetParams(freq="QS", h=4, seasonality=4), _panel(), "mean", None, None
    )
    out = mean._out_of_sample_anomalies(ds, VAR(), 95)
    assert out["unique_id"].nunique() == 3 and "VAR-hi-95" in out.columns


def test_input_ljung_box_runs_on_the_differences_of_a_unit_root():
    rng = np.random.default_rng(0)
    walk, noise = np.cumsum(rng.normal(size=300)), rng.normal(size=300)
    ds = pd.date_range("2000-01-01", periods=300, freq="MS")
    train = pd.concat(
        [
            pd.DataFrame({"unique_id": "walk", "ds": ds, "y": walk}),
            pd.DataFrame({"unique_id": "noise", "ds": ds, "y": noise}),
        ]
    )
    note = mean.diagnostics(train, 12)
    walk_line = next(ln for ln in note.splitlines() if ln.startswith("walk:"))
    noise_line = next(ln for ln in note.splitlines() if ln.startswith("noise:"))
    assert "differences of order 1" in walk_line
    assert "differences" not in noise_line
    lags = int(walk_line.split("ljungbox (lag ")[1].split(",")[0])
    expected = acorr_ljungbox(np.diff(walk), lags=[lags])["lb_pvalue"].iloc[0]
    assert f"p={expected:.3g}" in walk_line


def test_features_of_each_series_are_its_own():
    # Colab cell 7: the three series showed the features of the whole panel
    from test_end_to_end import _llm  # noqa: PLC0415

    from timecopilot.agent import TimeCopilot
    from timecopilot.models.stats import SeasonalNaive

    rng = np.random.default_rng(0)
    ds = pd.date_range("2000-01-01", periods=120, freq="MS")
    df = pd.concat(
        [
            pd.DataFrame({"unique_id": "noise", "ds": ds, "y": rng.normal(size=120)}),
            pd.DataFrame(
                {"unique_id": "walk", "ds": ds, "y": rng.normal(size=120).cumsum()}
            ),
        ],
        ignore_index=True,
    )
    tc = TimeCopilot(
        llm=_llm(
            ["SeasonalNaive"],
            "SeasonalNaive",
            first_args={"features": ["series_length", "acf_features"]},
        ),
        forecasters=[SeasonalNaive()],
    )
    tc.analyze(df, h=6, freq="MS", seasonality=12)
    feats = tc.features_df
    n = len(mean.history(tc.dataset)) // 2
    assert (feats["series_length"] == n).all()
    assert feats.loc["walk", "x_acf1"] > 0.8 > abs(feats.loc["noise", "x_acf1"])


def _nile():
    nile = sm.datasets.nile.load_pandas().data
    ds = pd.to_datetime(nile["year"].astype(int).astype(str) + "-01-01")
    return pd.DataFrame({"unique_id": "Nile", "ds": ds, "y": nile["volume"]})


@pytest.mark.parametrize("model", [ARDL(), AutoCES()])
def test_anomalies_of_an_annual_series(model):
    """Annual series: the season is one year, so two seasons are two values;
    a model with lags or a state-space model starts its windows after the
    comparison's history instead of crashing (Colab, Nile)."""
    dataset = ExperimentDataset(df=_nile(), freq="YS", h=5, seasonality=1)
    anomalies, text = mean.detect(dataset, model, 95)
    assert len(anomalies) > 0 and f"{model.alias}-anomaly" in anomalies


def test_prophet_gives_its_intervals():
    """The interval columns are named as QuantileConverter reads them
    (Prophet-q-2.5, not Prophet-q-2): without them the anomaly tool failed."""
    fc = Prophet().forecast(_nile(), h=2, freq="YS", level=[95])
    assert {"Prophet-lo-95", "Prophet-hi-95"} <= set(fc.columns)
    assert (fc["Prophet-lo-95"] < fc["Prophet"]).all()
