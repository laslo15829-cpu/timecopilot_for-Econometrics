"""Mean target: rolling windows, fixed specifications, tests and anomalies."""

import numpy as np
import pandas as pd
import pytest
from dieboldmariano import dm_test

from timecopilot.evaluation import mean
from timecopilot.models.stats import (
    AutoARIMA,
    AutoCES,
    AutoETS,
    HistoricAverage,
    SeasonalNaive,
    Theta,
)
from timecopilot.models.utils.forecaster import Forecaster
from timecopilot.utils.experiment_handler import ExperimentDataset


def _dataset(n=144, spike=None, n_series=1):
    rng = np.random.default_rng(1)
    t = np.arange(n)
    frames = []
    for k in range(n_series):
        y = 100 + t + 20 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 3, n)
        if spike is not None:
            y[spike] += 40
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": f"s{k}",
                    "ds": pd.date_range("1949-01-01", periods=n, freq="MS"),
                    "y": y,
                }
            )
        )
    return ExperimentDataset(df=pd.concat(frames), freq="MS", h=12, seasonality=12)


def test_windows_shrink_for_short_series():
    assert mean.n_windows(_dataset(144)) == mean.N_WINDOWS
    assert mean.n_windows(_dataset(60)) == 3  # (60 - 24) // 12
    assert mean.n_windows(_dataset(30)) == 1


def test_history_ends_before_the_first_window():
    ds = _dataset(144)
    hist = mean.history(ds)
    assert len(hist) == 144 - mean.N_WINDOWS * 12


@pytest.mark.parametrize("model", [AutoARIMA(), AutoETS(), AutoCES()])
def test_auto_models_choose_once_and_only_on_the_history(model, monkeypatch):
    ds = _dataset(144, n_series=2)
    calls = []
    original = type(model).fixed_specification

    def spy(self, y, freq, X=None):
        calls.append(len(y))
        return original(self, y, freq, X)

    monkeypatch.setattr(type(model), "fixed_specification", spy)
    mean._cross_validation(ds, [model], mean.n_windows(ds))
    # once per series, on the part before the first window
    assert calls == [144 - mean.N_WINDOWS * 12] * 2


def test_fixed_specification_does_not_search_again():
    ds = _dataset(144)
    y = mean.history(ds)["y"].to_numpy()
    fixed = AutoARIMA().fixed_specification(y, "MS")
    assert set(fixed.specification) == {"order", "seasonal_order", "season_length"}
    assert not fixed.selects_specification
    assert type(fixed.model).__name__ == "ARIMA"  # not AutoARIMA
    ets = AutoETS().fixed_specification(y, "MS")
    assert (
        len(ets.specification["model"]) == 3 and "Z" not in ets.specification["model"]
    )
    assert SeasonalNaive().fixed_specification(y, "MS").alias == "SeasonalNaive"


def test_every_default_mean_model_declares_if_it_selects():
    from timecopilot.agent import DEFAULT_MODELS

    auto = {m.alias for m in DEFAULT_MODELS if m.selects_specification}
    assert auto == {
        "AutoARIMA",
        "AutoETS",
        "AutoCES",
        "AutoARIMABoxCox",
        "AutoETSBoxCox",
        "SARIMAX",
        "ARDL",
        "UnobservedComponentsX",
        "VAR",
        "VECM",
        "DynamicFactor",
    }
    assert all(isinstance(m, Forecaster) for m in DEFAULT_MODELS)


def test_compare_keeps_the_last_window_out_of_the_choice():
    ds = _dataset(144)
    models = [AutoETS(), SeasonalNaive(), Theta(), HistoricAverage()]
    eval_df, cv, note = mean.compare(ds, models)
    assert cv["cutoff"].nunique() == mean.N_WINDOWS
    sel, last = mean._selection(cv, mean.N_WINDOWS)
    assert sel["ds"].max() < last["ds"].min()
    # eval_df is the MASE of the comparison windows only, as utilsforecast computes it
    expected = mean.score(sel.drop(columns="scale"), mean.history(ds), ["AutoETS"], 12)[
        "AutoETS"
    ].mean()
    assert np.isclose(eval_df["AutoETS"].iloc[0], expected)
    assert f"{mean.N_WINDOWS - 1} rolling window(s)" in note
    assert "Diebold-Mariano" in note and "Model Confidence Set" in note
    assert "adf p=" in note and "kpss p=" in note
    assert "ljungbox (lag 16, differences of order 1) p=" in note  # 84 points / 5


def test_scaled_errors_average_to_the_mase():
    ds = _dataset(144)
    _, cv, _ = mean.compare(ds, [AutoETS(), SeasonalNaive()])
    sel, _ = mean._selection(cv, mean.N_WINDOWS)
    losses = mean._scaled_errors(sel, ["AutoETS"])
    expected = mean.score(sel.drop(columns="scale"), mean.history(ds), ["AutoETS"], 12)[
        "AutoETS"
    ].mean()
    assert np.isclose(losses["AutoETS"].mean(), expected)


def test_dm_on_scaled_errors_matches_the_package():
    ds = _dataset(144)
    eval_df, cv, note = mean.compare(ds, [AutoETS(), SeasonalNaive()])
    sel, _ = mean._selection(cv, mean.N_WINDOWS)
    stat, p = dm_test(
        sel["y"].tolist(),
        sel["AutoETS"].tolist(),
        sel["SeasonalNaive"].tolist(),
        loss=lambda a, f: abs(a - f) / sel["scale"].iloc[0],
        h=12,
        variance_estimator="bartlett",
    )
    assert f"stat={stat:.2f}, p-value={p:.3f}" in note


def test_after_choice_uses_only_the_last_window():
    ds = _dataset(144)
    _, cv, _ = mean.compare(ds, [AutoETS(), SeasonalNaive()])
    _, last = mean._selection(cv, mean.N_WINDOWS)
    text = mean.after_choice(cv, "AutoETS")
    value = (np.abs(last["y"] - last["AutoETS"]) / last["scale"]).mean()
    assert f"MASE {value:.4f}" in text and "not used to choose" in text
    assert mean.after_choice(cv[cv["cutoff"] == cv["cutoff"].min()], "AutoETS") == ""


def test_anomalies_are_out_of_sample_and_find_the_spike():
    ds = _dataset(144, spike=100)
    # SeasonalNaive follows the season; AutoETS picks a non-seasonal spec on the
    # first 24 points here, so its errors are wide and the bound rightly wider.
    anomalies, text = mean.detect(ds, SeasonalNaive(), 99)
    flagged = anomalies.loc[anomalies["SeasonalNaive-anomaly"], "ds"]
    assert set(flagged) == {pd.Timestamp("1957-05-01")}
    assert (anomalies["ds"] > anomalies["cutoff"]).all()  # forecast, not fitted
    assert anomalies["ds"].min() > ds.df["ds"].iloc[23]  # after two seasons


def test_anomaly_rate_stays_near_the_level():
    # Bounds come from the observed out-of-sample errors, not the model's own
    # interval: without a spike, about 5% of points at 95%, not a third.
    anomalies, _ = mean.detect(_dataset(144), AutoETS(), 95)
    assert anomalies["AutoETS-anomaly"].mean() < 0.15


def test_ljung_box_lags_follow_the_textbook_rule():
    assert mean.ljung_box_lags(12, 1000) == 24
    assert mean.ljung_box_lags(1, 1000) == mean.LJUNG_BOX_LAGS
    assert mean.ljung_box_lags(12, 60) == 12  # at most n / 5
