"""Preprocessing learned in each fit (Box-Cox, seasonal adjustment, missing
values), the model tiers of the mean and result.plot()."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from timecopilot.agent import TimeCopilot
from timecopilot.evaluation import mean
from timecopilot.evaluation.targets import get_target
from timecopilot.models.ml import AutoLGBM
from timecopilot.models.stats import MSTL, AutoETS, SeasonalNaive, Theta
from timecopilot.models.utils.preprocessing import BoxCox, Interpolated, fill_missing
from timecopilot.utils.experiment_handler import (
    DatasetParams,
    ExperimentDataset,
    ExperimentDatasetParser,
    _fill_dates,
)

sys.path.insert(0, str(Path(__file__).parent))
from test_end_to_end import H, _llm  # noqa: E402

N = 120


def _multiplicative(n=N, uid="a", seed=0):
    """A series whose seasonal swings grow with its level (log-normal)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = np.exp(4 + 0.01 * t + 0.15 * np.sin(2 * np.pi * t / 12))
    y = y * np.exp(rng.normal(0, 0.03, n))
    ds = pd.date_range("2000-01-01", periods=n, freq="MS")
    return pd.DataFrame({"unique_id": uid, "ds": ds, "y": y})


@pytest.mark.parametrize("model", [BoxCox(Theta()), MSTL()])
def test_a_window_learns_its_transform_on_its_training_part_only(model):
    """The forecast of a cross-validation window is the forecast made from
    its training part alone, and changing the values it is judged on does
    not change it: the transform never sees them."""
    df = _multiplicative()
    cv = model.cross_validation(df, h=H, freq="MS", n_windows=2)
    first = cv[cv["cutoff"] == cv["cutoff"].min()]
    train = df[df["ds"] <= first["cutoff"].iloc[0]]
    alone = model.forecast(train, h=H, freq="MS")
    np.testing.assert_allclose(first[model.alias], alone[model.alias])
    later = df["ds"] > first["cutoff"].iloc[0]
    shocked = df.assign(y=np.where(later, df["y"] * 5, df["y"]))
    cv2 = model.cross_validation(shocked, h=H, freq="MS", n_windows=2)
    first2 = cv2[cv2["cutoff"] == cv2["cutoff"].min()]
    np.testing.assert_allclose(first2[model.alias], first[model.alias])


def test_boxcox_learns_one_lambda_per_series_and_inverts_the_intervals():
    df = pd.concat([_multiplicative(), _multiplicative(uid="b", seed=1)])
    model = BoxCox(AutoETS())
    fc = model.forecast(df, h=H, freq="MS", level=[95])
    assert set(model.lambdas_) == {"a", "b"}
    # log-normal data: Guerrero's lambda is close to 0 (the log)
    assert all(abs(lam) < 0.3 for lam in model.lambdas_.values())
    lo, hi = fc["AutoETSBoxCox-lo-95"], fc["AutoETSBoxCox-hi-95"]
    assert (lo < fc["AutoETSBoxCox"]).all() and (fc["AutoETSBoxCox"] < hi).all()
    assert "Box-Cox lambda (Guerrero)" in model.inference_text()


def test_boxcox_keeps_the_specification_of_the_auto_model():
    df = _multiplicative()
    model = BoxCox(AutoETS())
    assert model.selects_specification
    fixed = model.fixed_specification(df["y"].to_numpy(), "MS")
    assert isinstance(fixed, BoxCox) and fixed.alias == "AutoETSBoxCox"
    assert "model" in fixed.model.specification
    assert fixed.forecast(df, h=H, freq="MS")["AutoETSBoxCox"].notna().all()


def test_models_that_do_not_apply_are_left_out_with_a_note():
    df = _multiplicative()
    df.loc[3, "y"] = 0.0
    dataset = type("D", (), {"df": df, "seasonality": 1})()
    kept, note = mean.usable(dataset, [BoxCox(Theta()), MSTL(), Theta()])
    assert [m.alias for m in kept] == ["Theta"]
    assert "ThetaBoxCox (defined on positive values only" in note
    assert "MSTL (they need a seasonal series" in note


def test_ml_neural_and_foundation_models_are_optional_in_the_mean():
    assert AutoLGBM.optional and not AutoETS.optional
    assert BoxCox(AutoLGBM()).optional and not BoxCox(AutoETS()).optional


def test_required_models_are_always_compared_and_result_plots():
    df = _multiplicative()
    forecasters = [SeasonalNaive(), Theta(), BoxCox(Theta()), MSTL()]
    # the LLM names one model only: the others are compared all the same
    tc = TimeCopilot(llm=_llm(["Theta"], "ThetaBoxCox"), forecasters=forecasters)
    result = tc.analyze(df, h=H, freq="MS", seasonality=12)
    assert {"SeasonalNaive", "Theta", "ThetaBoxCox", "MSTL"} <= set(
        result.eval_df.columns
    )
    assert "Box-Cox lambda (Guerrero)" in result.report
    # the report says what was done to the data before the selected model
    assert "## Preprocessing\nThetaBoxCox: Box-Cox transform of y" in result.report
    fig = result.plot()
    assert fig is not None


def test_fill_missing_uses_the_data_given_only():
    ds = pd.date_range("2000-01-01", periods=6, freq="MS")
    df = pd.DataFrame(
        {"unique_id": "a", "ds": ds, "y": [np.nan, 1.0, np.nan, 3.0, 4.0, np.nan]}
    )
    out = fill_missing(df)
    assert list(out["ds"]) == list(ds[1:])  # the leading gap is dropped
    # inside: interpolated in time (1 March is 29 of the 60 days from 1 February)
    assert out["y"].iloc[1] == pytest.approx(1 + 2 * 29 / 60)
    assert out["y"].iloc[-1] == 4.0  # at the end: carried forward


def test_a_value_missing_before_the_cutoff_is_never_filled_from_the_window():
    df = _multiplicative()
    model = Interpolated(Theta())
    cv = model.cross_validation(df, h=H, freq="MS", n_windows=1)
    cutoff = cv["cutoff"].iloc[0]
    gap = df.assign(y=np.where(df["ds"] == cutoff, np.nan, df["y"]))
    train = gap[gap["ds"] <= cutoff]
    expected = Theta().forecast(fill_missing(train), h=H, freq="MS")
    cv = model.cross_validation(gap, h=H, freq="MS", n_windows=1)
    np.testing.assert_allclose(cv["Theta"], expected["Theta"])
    # the last training value is the one before it, carried forward
    assert fill_missing(train)["y"].iloc[-1] == train["y"].iloc[-2]


def test_missing_values_and_dates_run_end_to_end():
    df = _multiplicative()
    df.loc[[30, 31, 70], "y"] = np.nan
    df = df.drop(index=[50, 51])  # two dates missing
    forecasters = [SeasonalNaive(), Theta(), AutoETS()]
    tc = TimeCopilot(llm=_llm(["Theta"], "AutoETS"), forecasters=forecasters)
    with pytest.warns(UserWarning, match="2 missing date"):
        result = tc.analyze(df, h=H, freq="MS", seasonality=12)
    assert "y has 5 missing value(s)" in result.output.model_comparison
    assert "2 missing date(s) inside the series added" in result.report
    assert "AutoETS: missing values of y filled in each fit" in result.report
    assert result.fcst_df["AutoETS"].notna().all()
    assert result.eval_df[["Theta", "AutoETS"]].notna().all(axis=None)


def test_a_complete_series_is_left_as_given():
    """No missing date or value: the data and the model are the ones given,
    and the report says no preprocessing was done."""
    df = _multiplicative()
    full, added = _fill_dates(df, "MS")
    assert added == 0
    pd.testing.assert_frame_equal(full, df)
    dataset = ExperimentDataset(df=df, freq="MS", h=H, seasonality=12)
    model = Theta()
    assert mean.ready(dataset, model) is model
    assert mean.history(dataset)["y"].equals(df["y"].iloc[: len(mean.history(dataset))])
    assert mean.preprocessing(dataset, model).startswith("None")


def test_returns_are_never_preprocessed():
    """Variance target: no date added, no value filled (an interpolated return
    would lower the variance), and the report says so."""
    rng = np.random.default_rng(0)
    ds = pd.bdate_range("2020-01-01", periods=300)
    df = pd.DataFrame({"unique_id": "r", "ds": ds, "y": rng.normal(0, 1, 300)})
    gap = df.drop(index=[100, 101]).reset_index(drop=True)
    params = DatasetParams(freq="B", h=1, seasonality=5)
    dataset = ExperimentDatasetParser._finalize_params(params, gap, "variance")
    assert dataset.target == "variance" and dataset.dates_added == 0
    pd.testing.assert_frame_equal(dataset.df[["unique_id", "ds", "y"]], gap)
    note = get_target("variance").preprocessing(dataset, None)
    assert note.startswith("None: the returns are used as given")
