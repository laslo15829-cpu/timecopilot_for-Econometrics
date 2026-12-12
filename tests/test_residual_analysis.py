"""PR 12: residual analysis of every model, out-of-sample error tests, input
tests and the academic table. Each number is compared with the package that
computes it, called directly."""

import matplotlib
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from arch import arch_model
from arch.unitroot import ADF, KPSS
from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    breaks_cusumolsresid,
    het_arch,
    het_breuschpagan,
)
from statsmodels.tsa.statespace.sarimax import SARIMAX as SMSARIMAX
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from timecopilot.agent import TimeCopilot
from timecopilot.evaluation import estimation, measures
from timecopilot.evaluation.mean import error_text, input_tests
from timecopilot.models.econometrics import ARDL, SARIMAX, VAR
from timecopilot.models.stats import GARCH

matplotlib.use("Agg")


def _macro() -> pd.DataFrame:
    m = sm.datasets.macrodata.load_pandas().data
    ds = pd.period_range("1959Q1", periods=len(m), freq="Q").to_timestamp()
    return pd.DataFrame(
        {
            "unique_id": "c",
            "ds": ds,
            "y": np.log(m.realcons),
            "income": np.log(m.realdpi),
        }
    )


def _panel() -> pd.DataFrame:
    m = sm.datasets.macrodata.load_pandas().data
    ds = pd.period_range("1959Q1", periods=len(m), freq="Q").to_timestamp()
    return pd.concat(
        [
            pd.DataFrame({"unique_id": c, "ds": ds, "y": np.log(m[c])})
            for c in ("realgdp", "realcons", "realinv")
        ]
    )


def _returns(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    r, s2 = np.empty(n), 1.0
    for i in range(n):
        s2 = 0.05 + 0.08 * (r[i - 1] ** 2 if i else 1.0) + 0.9 * s2
        r[i] = np.sqrt(s2) * rng.normal()
    ds = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"unique_id": "r", "ds": ds, "y": r})


def test_residual_tests_match_statsmodels():
    rng = np.random.default_rng(0)
    e = rng.normal(size=300)
    X = np.column_stack([np.ones(300), rng.normal(size=(300, 2))])
    out = measures.residual_tests(e, X, ols=True, n_params=3)
    lb = acorr_ljungbox(e, lags=[10])
    assert out["ljungbox"][1] == pytest.approx(lb["lb_pvalue"].iloc[0])
    lb2 = acorr_ljungbox(e**2, lags=[10])
    assert out["ljungbox_squared"][1] == pytest.approx(lb2["lb_pvalue"].iloc[0])
    assert out["arch_lm"][1] == pytest.approx(het_arch(e, nlags=10)[1])
    assert out["breusch_pagan"][1] == pytest.approx(het_breuschpagan(e, X)[1])
    assert out["cusum"][1] == pytest.approx(breaks_cusumolsresid(e, ddof=3)[1])
    assert "durbin_watson" in out and "white" in out


def test_standardized_residuals_have_no_durbin_watson_and_no_cusum():
    out = measures.residual_tests(
        np.random.default_rng(1).normal(size=200), standardized=True
    )
    assert set(out) == {"ljungbox", "ljungbox_squared", "arch_lm", "jarque_bera"}


def test_state_space_residuals_drop_the_diffuse_start():
    """The first residual of an integrated SARIMAX is the level of the series:
    it is dropped (loglikelihood_burn), so the tests see forecast errors."""
    df = _macro()
    model = SARIMAX()
    model.estimate(df, 1, "QS-OCT")
    spec = model.fits_["c"].specification
    res = SMSARIMAX(
        df["y"].to_numpy(),
        exog=df[["income"]].to_numpy(),
        order=spec["order"],
        seasonal_order=spec["seasonal_order"],
        trend=spec["trend"],
    ).fit(disp=False)
    e = model.residuals()["c"].values[:, 0]
    np.testing.assert_allclose(e, np.asarray(res.resid)[res.loglikelihood_burn :])
    assert abs(e[0]) < 0.1  # a quarterly growth error, not log consumption (~7)


def test_every_estimated_model_gets_its_residual_tests():
    tc = TimeCopilot(llm="test")
    result = tc.estimate(_macro(), models=["SARIMAX", "ARDL", "AutoARIMA"])
    diag = result.table[result.table["kind"] == "diagnostic"]
    assert set(diag["model"]) == {"SARIMAX", "ARDL"}
    assert "cusum" in set(diag.loc[diag["model"] == "ARDL", "term"])
    assert "cusum" not in set(diag.loc[diag["model"] == "SARIMAX", "term"])
    assert {"breusch_pagan", "white"} <= set(diag["term"])
    assert "tests:" in result.text


def test_ardl_residual_tests_are_those_of_its_residuals():
    df = _macro()
    model = ARDL()
    model.estimate(df, 1, "QS-OCT")
    res = model.residuals()["c"]
    rows = estimation.diagnostic_rows("c", res)
    lb = rows.loc[rows["term"] == "ljungbox", "pvalue"].iloc[0]
    e = res.values[:, 0]
    assert lb == pytest.approx(acorr_ljungbox(e, lags=[10])["lb_pvalue"].iloc[0])


def test_multivariate_residual_tests_per_equation():
    model = VAR()
    table = model.estimate(_panel(), 1, "QS-OCT")
    key = next(iter(model.residuals()))
    rows = estimation.diagnostic_rows(key, model.residuals()[key])
    assert {"realcons: ljungbox", "realgdp: cusum", "realinv: arch_lm"} <= set(
        rows["term"]
    )
    assert not table.empty


def test_variance_residuals_are_the_standardized_residuals_of_arch():
    df = _returns()
    model = GARCH()
    model.estimate(df, 1, "B")
    res = arch_model(df["y"].to_numpy(), rescale=False, **model._spec()).fit(disp="off")
    np.testing.assert_allclose(
        model.residuals()["r"].values[:, 0], res.std_resid, rtol=1e-6
    )
    assert model.residuals()["r"].standardized


def test_error_tests_match_a_hac_regression():
    rng = np.random.default_rng(2)
    f = rng.normal(size=60)
    y = 0.3 + f + rng.normal(size=60)
    out = measures.error_tests(y, f, h=3)
    bias = sm.OLS(y - f, np.ones(60)).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    assert out["bias_pvalue"] == pytest.approx(bias.pvalues[0])
    mz = sm.OLS(y, sm.add_constant(f)).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    wald = mz.wald_test((np.eye(2), np.array([0.0, 1.0])), scalar=True)
    assert out["mincer_zarnowitz_pvalue"] == pytest.approx(wald.pvalue)
    assert np.isnan(measures.error_tests(y, np.zeros(60))["mincer_zarnowitz_pvalue"])


def test_variance_error_tests_see_a_wrong_scale():
    rng = np.random.default_rng(4)
    v = np.exp(0.5 * rng.normal(size=1000))
    r = rng.normal(size=1000) * np.sqrt(v)
    good = measures.variance_error_tests(r, v)
    bad = measures.variance_error_tests(r, 2 * v)
    assert good["z2_mean_pvalue"] > 0.05 > bad["z2_mean_pvalue"]
    assert bad["z2_mean"] == pytest.approx(good["z2_mean"] / 2)


def test_error_text_covers_every_model():
    rng = np.random.default_rng(5)
    cv = pd.DataFrame(
        {"y": rng.normal(size=40), "A": rng.normal(size=40), "B": rng.normal(size=40)}
    ).assign(scale=2.0)
    text = error_text(cv, ["A", "B"], h=4)
    lines = text.splitlines()
    assert "Mincer-Zarnowitz" in lines[0]
    assert [line.split()[0] for line in lines[2:]] == ["A", "B"]


def test_structural_breaks_find_a_break_and_none_in_noise():
    rng = np.random.default_rng(6)
    x = rng.normal(size=200)
    y = np.r_[1 + 2 * x[:80], 3 + 0.5 * x[80:]] + 0.3 * rng.normal(size=200)
    assert measures.structural_breaks(y, x) == [80]
    assert measures.structural_breaks(rng.normal(size=200)) == []


def test_unit_root_pvalues_are_those_of_arch():
    y = np.random.default_rng(7).normal(size=200).cumsum()
    out = measures.unit_root_pvalues(y)
    assert out["ADF"] == pytest.approx(ADF(y).pvalue)
    assert out["KPSS"] == pytest.approx(KPSS(y).pvalue)
    assert set(out) == set(measures.UNIT_ROOT_TESTS)


def test_johansen_rank_of_a_cointegrated_pair():
    rng = np.random.default_rng(8)
    w = rng.normal(size=300).cumsum()
    Y = np.column_stack([w, w + rng.normal(size=300), rng.normal(size=300).cumsum()])
    ranks = measures.johansen_ranks(Y)
    assert ranks == {"trace": 1, "max_eigenvalue": 1}
    res = coint_johansen(Y, 0, 1)
    assert res.lr1[0] > res.cvt[0, 1]


def test_input_tests_name_every_series_and_the_rank():
    lines = input_tests(_panel(), [])
    for uid in ("realgdp", "realcons", "realinv"):
        assert any(line.startswith(f"{uid}: ADF") for line in lines)
        assert any(line.startswith(f"{uid}: breaks") for line in lines)
    assert lines[-1].startswith("Johansen cointegration rank")


def test_academic_table_cells_come_from_the_table():
    tc = TimeCopilot(llm="test")
    result = tc.estimate(_macro(), models=["SARIMAX", "ARDL"])
    out = result.academic_table()
    coef = result.table[(result.table["kind"] == "coefficient")]
    for row in coef.itertuples():
        cell = out.loc[row.term, row.model]
        assert cell.startswith(f"{row.estimate:.4g}")
        stars = (
            "***"
            if row.pvalue < 0.01
            else "**"
            if row.pvalue < 0.05
            else "*"
            if row.pvalue < 0.1
            else ""
        )
        assert cell.split(" [")[0] == f"{row.estimate:.4g}{stars} ({row.std_error:.3g})"
    assert out.loc["Observations", "ARDL"] == "199"
    assert out.loc["Mean of y", "SARIMAX"] == f"{_macro()['y'].mean():.4g}"
    assert out.loc["cusum p", "SARIMAX"] == ""


def test_residual_plot_and_estimate_plot():
    tc = TimeCopilot(llm="test")
    result = tc.estimate(_panel(), models=["VAR"])
    fig = result.plot_residuals("VAR")
    assert len(fig.axes) == 9  # 3 equations x (series, ACF, QQ)
    assert result.plot() is not None
    with pytest.raises(ValueError, match="No residuals"):
        result.plot_residuals("SARIMAX")
