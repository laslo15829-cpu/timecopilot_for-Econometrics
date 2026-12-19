import warnings

import numpy as np
import pandas as pd
import pytest
from arch.univariate import GARCH as GARCHVol
from arch.univariate import StudentsT, ZeroMean

from timecopilot.evaluation import target_from_text
from timecopilot.evaluation.measures import (
    add_risk_columns,
    christoffersen,
    describe_fits,
    dm_summary,
    half_life,
    looks_like_prices,
    mcs_summary,
    qlike_pointwise,
    variance_diagnostics,
)
from timecopilot.evaluation.variance import check_input, factual_text
from timecopilot.models.stats import EWMA, GARCH, AutoGARCH, StochVol
from timecopilot.models.utils.forecaster import VolatilityFit
from timecopilot.utils.experiment_handler import DatasetParams, ExperimentDatasetParser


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
    warning = check_input(df)
    assert "S_PX" in warning and "S_RET" not in warning


def test_var_and_es_from_arch_laws():
    f = pd.DataFrame({"unique_id": ["a", "b"], "ds": ["2024-01-01"] * 2, "M": 1.0})
    fits = {"b": VolatilityFit(params={"nu": 5.07}, dist="t")}
    out = add_risk_columns(f, "M", fits, alpha=0.01)
    assert abs(out["M-VaR-99"].iloc[0] - 2.326) < 1e-3  # normal
    assert abs(out["M-ES-99"].iloc[0] - 2.665) < 1e-3
    assert out["M-ES-99"].iloc[1] > out["M-ES-99"].iloc[0]  # Student: fatter tail


def test_fitted_params_are_kept():
    df = pd.DataFrame(
        {
            "unique_id": "s",
            "ds": pd.bdate_range("2024-01-01", periods=1500),
            "y": _returns(),
        }
    )
    g = GARCH()
    g.forecast(df, h=5, freq="B")
    fit = g.fits_["s"]
    assert {"omega", "alpha[1]", "beta[1]", "nu"} <= set(fit.params)
    assert g.fitted_params_["s"] == fit.params and fit.dist == "t"
    assert 0.9 < fit.persistence < 1 and half_life(fit.persistence) > 5
    e = EWMA()
    e.forecast(df, h=5, freq="B")
    assert e.fits_["s"].persistence == 1
    eg = GARCH(vol="EGARCH")
    eg.forecast(df, h=5, freq="B")
    fit = eg.fits_["s"]
    assert fit.persistence == fit.params["beta[1]"]
    ap = GARCH(vol="APARCH", o=1)
    ap.forecast(df, h=1, freq="B")
    assert np.isnan(ap.fits_["s"].persistence)  # no simple formula: n/a


def test_factual_text_has_only_numbers():
    from types import SimpleNamespace

    fcst = pd.DataFrame(
        {
            "unique_id": "s",
            "ds": pd.bdate_range("2024-01-01", periods=2),
            "M": [1.0, 1.21],
        }
    )
    params = {
        "s": VolatilityFit(
            params={"omega": 0.05, "alpha[1]": 0.1, "beta[1]": 0.85},
            persistence=0.95,
        )
    }
    result = SimpleNamespace(
        output=SimpleNamespace(selected_model="M"),
        features_df=None,
        eval_df=pd.DataFrame({"metric": ["qlike"], "M": [1.2], "EWMA": [1.3]}),
        fcst_df=add_risk_columns(fcst, "M", params, alpha=0.01),
        fits=params,
    )
    text = factual_text(result)
    assert text["model_comparison"] == (
        "QLIKE (lower is better): M=1.2000, EWMA=1.3000. Lowest: M."
    )
    assert "persistence=0.9500" in text["risk_analysis"]
    assert "s 2024-01-02: sigma=1.1000, M-VaR-99=2.5590" in text["risk_analysis"]


def test_one_step_forecasts_reestimate_each_day():
    y = _returns(800)
    f, fits = GARCH().one_step_variance(y, 100)
    assert f.shape == (100,) and len(fits) == 100
    # day i: GARCH re-estimated on the 700 returns just before it (rolling)
    assert np.isclose(f[0], GARCH()._forecast_variance(y[:700], 1)[0])
    assert np.isclose(f[-1], GARCH()._forecast_variance(y[99:799], 1)[0])
    assert fits[0].params != fits[-1].params
    # EWMA: the last forecast is the EWMA forecast made the day before
    e, _ = EWMA().one_step_variance(y, 100)
    assert np.isclose(e[-1], EWMA()._forecast_variance(y[:-1], 1)[0])
    # AutoGARCH: specification chosen once on y[:700], then re-estimated daily
    auto = AutoGARCH()
    assert np.all(auto.one_step_variance(y, 100)[0] > 0) and auto.selected_
    # the selection made on the full sample is kept after the test period
    full = AutoGARCH(vols=("GARCH", "GJR"), max_p=1, max_q=1, dists=("normal", "t"))
    full._forecast_variance(y, 1)
    chosen = (full.selected_, full.selected_spec_)
    full.one_step_variance(y[:300], 100)
    assert (full.selected_, full.selected_spec_) == chosen


def _cv_and_eval():
    y = np.random.default_rng(0).normal(0, 1, 250)
    cv = pd.DataFrame({"y": y, "GOOD": 1.0, "BAD": 4.0, "EWMA": 1.1})
    models = ["GOOD", "BAD", "EWMA"]
    means = {m: [qlike_pointwise(y, cv[m]).mean()] for m in models}
    return cv, pd.DataFrame({"metric": ["qlike"], **means}), models


def test_dm_summary():
    cv, eval_df, models = _cv_and_eval()
    text = dm_summary(cv, eval_df, models)
    assert "GOOD vs EWMA" in text and "GOOD vs BAD" not in text


def test_mcs_summary():
    cv, _, models = _cv_and_eval()
    text = mcs_summary(cv, models)
    included = text.split(":")[1].split(".")[0]
    assert "GOOD" in included and "BAD" not in included


def test_mcs_with_identical_forecasts():
    cv, _, models = _cv_and_eval()
    cv["SAME"] = cv["GOOD"]
    text = mcs_summary(cv, models + ["SAME"])
    assert "GOOD p=1.000" in text and "SAME p=1.000" in text


def test_arch_lm_separates_garch_from_noise():
    assert variance_diagnostics(_returns())["arch_lm"] < 0.01
    noise = np.random.default_rng(1).normal(size=1500)
    assert variance_diagnostics(noise)["arch_lm"] > 0.05


def test_christoffersen():
    hits = np.zeros(250, dtype=bool)
    hits[[20, 90, 160]] = True  # 3 exceedances, about the 2.5 expected at 1%
    assert christoffersen(hits)[1] > 0.05
    hits[100:110] = True  # 13 exceedances, ten in a row
    assert christoffersen(hits)[1] < 0.01


def test_target_priority():
    df = pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2024-01-01", periods=300), "y": 0.0}
    )

    def finalize(query_target, explicit):
        params = DatasetParams(freq="B", h=5, seasonality=5, target=query_target)
        return ExperimentDatasetParser._finalize_params(params, df, explicit).target

    assert finalize("variance", None) == "variance"  # read from the query
    assert finalize("variance", "mean") == "mean"  # explicit wins
    assert finalize("volatility", None) == "mean"  # nonsense ignored
    assert finalize(None, None) == "mean"  # default


def test_target_from_text():
    assert target_from_text("Forecast the volatility of the CAC 40.") == "variance"
    assert target_from_text("What is the conditional variance?") == "variance"
    assert target_from_text("Give me the 99% VaR") == "variance"
    assert target_from_text("Fit a GARCH and the expected shortfall") == "variance"
    assert target_from_text("Fit a VAR on these series") is None  # VAR, not VaR
    assert target_from_text("Forecast sales for 12 months") is None
    assert target_from_text(None) is None


def test_target_keywords_beat_the_llm():
    df = pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2024-01-01", periods=300), "y": 0.0}
    )

    def finalize(llm_target, explicit, query):
        params = DatasetParams(freq="B", h=5, seasonality=5, target=llm_target)
        return ExperimentDatasetParser._finalize_params(
            params, df, explicit, query
        ).target

    assert finalize("mean", None, "Forecast the volatility") == "variance"
    assert finalize("mean", "mean", "Forecast the volatility") == "mean"  # explicit
    assert finalize(" Variance ", None, "How risky is it?") == "variance"  # LLM
    assert finalize(None, None, "Forecast sales") == "mean"


def _dataset(n, target="variance"):
    from timecopilot.utils.experiment_handler import ExperimentDataset

    df = pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2020-01-01", periods=n)}
    ).assign(y=_returns(n))
    return ExperimentDataset(df=df, freq="B", h=5, seasonality=5, target=target)


def test_reversed_input_gives_the_same_data():
    df = _dataset(300).df
    reverse = df.iloc[::-1].reset_index(drop=True)
    pd.testing.assert_frame_equal(ExperimentDatasetParser._validate_df(reverse), df)


def test_repeated_dates_warn():
    import pytest

    df = _dataset(300).df
    with pytest.warns(UserWarning, match="1 repeated dates"):
        ExperimentDatasetParser._validate_df(pd.concat([df, df.tail(1)]))


def test_selection_days_come_before_the_backtest_days():
    from timecopilot.evaluation.variance import compare, detect

    data = _dataset(800)
    _, cv, note = compare(data, [EWMA()])
    bt, text = detect(data, EWMA(), 99)
    assert cv is not None and bt is not None
    assert len(cv) == 250 and len(bt) == 250
    assert cv["ds"].max() < bt["ds"].min()  # chosen without the backtest days
    assert "kept for the VaR backtest" in note and "optimistic" not in text


def test_short_series_says_the_backtest_is_optimistic():
    from timecopilot.evaluation.variance import compare

    _, cv, note = compare(_dataset(520), [EWMA()])
    assert cv is not None
    assert len(cv) == 250 and "p-values are optimistic" in note


def test_history_leaves_out_the_evaluation_days():
    from timecopilot.evaluation import TARGETS

    variance, mean = _dataset(800), _dataset(800, "mean")
    assert len(TARGETS["variance"].history(variance)) == 300  # 800 - 250 - 250
    assert len(TARGETS["mean"].history(mean)) == 775  # 800 - N_WINDOWS * h


def _resolve(explicit, query, llm):
    return ExperimentDatasetParser._resolve_target(explicit, query, llm)


def test_target_conflict_warns_and_keeps_the_priority():
    with pytest.warns(UserWarning, match="the query's keywords names 'variance'"):
        target, note = _resolve("mean", "Forecast the volatility", None)
    assert target == "mean"
    assert "target argument" in note
    with pytest.warns(UserWarning, match="LLM's reading of the query names 'mean'"):
        target, _ = _resolve(None, "Forecast the volatility", "mean")
    assert target == "variance"
    with pytest.warns(UserWarning, match="LLM's reading of the query names 'mean'"):
        target, _ = _resolve("variance", "How risky is it?", "mean")
    assert target == "variance"


@pytest.mark.parametrize(
    ("explicit", "query", "llm", "expected"),
    [
        ("variance", "Forecast the volatility", "variance", "variance"),
        (None, "Forecast sales for 12 months", None, "mean"),
        (None, None, None, "mean"),
        (" Variance ", None, "nonsense", "variance"),
        (None, "How risky is it?", "variance", "variance"),
    ],
)
def test_target_without_conflict_is_silent(explicit, query, llm, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        target, note = _resolve(explicit, query, llm)
    assert (target, note) == (expected, "")


def test_unknown_explicit_target_raises():
    with pytest.raises(ValueError, match="target must be one of"):
        _resolve("volatility", None, None)


def test_target_note_reaches_the_dataset():
    df = pd.DataFrame(
        {"unique_id": "s", "ds": pd.bdate_range("2024-01-01", periods=300), "y": 0.0}
    )
    params = DatasetParams(freq="B", h=5, seasonality=5, target=None)
    with pytest.warns(UserWarning):
        ds = ExperimentDatasetParser._finalize_params(
            params, df, "mean", "Forecast the volatility"
        )
    assert ds.target == "mean"
    assert "'variance'" in ds.target_note


def _returns_df(n=1500):
    return pd.DataFrame(
        {
            "unique_id": "s",
            "ds": pd.bdate_range("2024-01-01", periods=n),
            "y": _returns(n),
        }
    )


def test_garch_inference_matches_arch():
    from arch import arch_model

    df = _returns_df()
    g = GARCH()
    g.forecast(df, h=1, freq="B")
    fit = g.fits_["s"]
    res = arch_model(df["y"].to_numpy(), mean="Zero", dist="t", rescale=False).fit(
        disp="off"
    )
    assert set(fit.std_errors) == set(fit.params) == set(fit.pvalues)
    for name in fit.params:
        assert np.isclose(fit.std_errors[name], res.std_err[name], rtol=1e-4)
        assert np.isclose(fit.pvalues[name], res.pvalues[name], rtol=1e-3, atol=1e-6)


def test_stochvol_inference_comes_from_statsmodels():
    df = _returns_df(600)
    sv = StochVol()
    sv.forecast(df, h=1, freq="B")
    fit = sv.fits_["s"]
    assert set(fit.std_errors) == set(fit.params) == set(fit.pvalues)
    assert all(v > 0 for v in fit.std_errors.values())


def test_set_parameters_have_no_inference():
    df = _returns_df(600)
    e = EWMA()
    e.forecast(df, h=1, freq="B")
    assert e.fits_["s"].std_errors == {} and e.fits_["s"].pvalues == {}
    assert "no standard errors" in describe_fits(e.fits_)


def test_describe_fits_writes_standard_errors():
    fit = VolatilityFit(
        params={"alpha[1]": 0.0849},
        std_errors={"alpha[1]": 0.0121},
        pvalues={"alpha[1]": 2.3e-12},
    )
    text = describe_fits({"s": fit})
    assert "alpha[1]=0.0849 (s.e. 0.0121, p=0.000)" in text
    assert "no standard errors" not in text


def test_mcs_names_and_leaves_out_models_with_non_finite_losses():
    import numpy as np
    import pandas as pd

    from timecopilot.evaluation.measures import mcs_summary

    rng = np.random.default_rng(0)
    losses = pd.DataFrame(
        {"A": rng.random(100) + 1, "B": rng.random(100) + 1.5, "C": rng.random(100)}
    )
    losses.loc[3, "C"] = np.nan
    text = mcs_summary(None, ["A", "B", "C"], losses=losses)
    assert "Left out of the MCS (non-finite losses): C." in text
    assert "C p=" not in text
