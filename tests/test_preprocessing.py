"""Preprocessing learned in each fit (Box-Cox, seasonal adjustment), the
model tiers of the mean and result.plot()."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from timecopilot.agent import TimeCopilot
from timecopilot.evaluation import mean
from timecopilot.models.ml import AutoLGBM
from timecopilot.models.stats import MSTL, AutoETS, SeasonalNaive, Theta
from timecopilot.models.utils.preprocessing import BoxCox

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
    fig = result.plot()
    assert fig is not None
