import importlib

import numpy as np
import pandas as pd
import pytest
from arch.univariate import GARCH as GARCHVol
from arch.univariate import StudentsT, ZeroMean

from timecopilot.evaluation.measures import qlike_pointwise, tail_factors
from timecopilot.models import foundation, ml, neural, stats
from timecopilot.models.stats import (
    EWMA,
    HARCH,
    ConstantVariance,
    MIDASHyperbolic,
    RiskMetrics2006,
    StochVol,
    ThetaVol,
)
from timecopilot.models.utils.forecaster import (
    LogVarianceForecaster,
    VolatilityFit,
    log_squares,
)


def _returns(n=600, seed=0):
    sim = ZeroMean(volatility=GARCHVol(), distribution=StudentsT(seed=seed))
    return sim.simulate([0.05, 0.1, 0.85, 6], n)["data"].to_numpy()


def _df(y):
    ds = pd.bdate_range("2020-01-01", periods=len(y))
    return pd.DataFrame({"unique_id": "s", "ds": ds, "y": y})


def _wrappers(module):
    return [
        getattr(module, n)
        for n in dir(module)
        if n.endswith("Vol")
        and isinstance(getattr(module, n), type)
        and issubclass(getattr(module, n), LogVarianceForecaster)
        and getattr(module, n) is not LogVarianceForecaster
        and "__init__" in vars(getattr(module, n))  # not a shared base class
    ]


LOCAL = _wrappers(foundation) + _wrappers(stats)
GLOBAL = _wrappers(ml) + _wrappers(neural)


def test_every_wrapper_is_found():
    assert len(_wrappers(ml)) == 8 and len(_wrappers(neural)) == 5
    # foundation: 11 on Python 3.10, more from 3.11 (TiRex, FlowState, ...)
    assert len(_wrappers(stats)) == 5 and len(_wrappers(foundation)) >= 11


@pytest.mark.parametrize("cls", LOCAL + GLOBAL, ids=lambda c: c.__name__)
def test_wrappers_carry_the_variance_tag(cls):
    assert "supported_targets" in cls.__dict__  # written in the class itself
    assert cls.supported_targets == frozenset({"variance"})


@pytest.mark.parametrize("cls", GLOBAL, ids=lambda c: c.__name__)
def test_global_models_are_not_batched(cls):
    # A global model learns across series: a batch would leak later days.
    assert cls.batch_one_step is False


@pytest.mark.parametrize("cls", LOCAL, ids=lambda c: c.__name__)
def test_local_models_are_batched(cls):
    assert cls.batch_one_step is True


def test_log_squares_maps_back_to_the_mean_of_squares():
    y = _returns()
    z, c = log_squares(y)
    assert np.exp(np.mean(z) + c) == pytest.approx(np.mean(y**2))


def test_wrapper_forecast_and_fit():
    model = ThetaVol()
    out = model.forecast(_df(_returns()), h=3, freq="B")
    assert (out["ThetaVol"] > 0).all() and len(out) == 3
    fit = model.fits_["s"]
    assert fit.dist == "normal" and np.isnan(fit.persistence) and "c" in fit.params


def test_batched_one_step_equals_day_by_day():
    y = _returns()
    model = ThetaVol()
    batch, fits = model.one_step_variance(y, 20)
    window = len(y) - 20
    first = model._forecast_variance(y[:window], 1)[0]
    last = model._forecast_variance(y[19 : window + 19], 1)[0]
    assert batch[0] == pytest.approx(first) and batch[-1] == pytest.approx(last)
    assert len(fits) == 20 and all(f.params for f in fits)


def test_batched_one_step_falls_back_per_day():
    class Broken(ThetaVol):
        def __init__(self):
            super().__init__(alias="Broken")
            self.base.forecast = lambda *a, **k: 1 / 0

    y = _returns()
    out, fits = Broken().one_step_variance(y, 5)
    assert out[0] == pytest.approx(np.var(y[:-5], ddof=1))
    assert not any(f.params for f in fits)


ESTIMATED = [StochVol, HARCH, MIDASHyperbolic, ConstantVariance]
FIXED = [EWMA, RiskMetrics2006]


@pytest.mark.parametrize("cls", ESTIMATED + FIXED)
def test_other_models_forecast_and_fit(cls):
    assert cls.supported_targets == frozenset({"variance"})
    model = cls()
    out = model.forecast(_df(_returns()), h=5, freq="B")
    assert (out[model.alias] > 0).all() and np.isfinite(out[model.alias]).all()
    fit = model.fits_["s"]
    assert 0 <= fit.persistence <= 1


@pytest.mark.parametrize("cls", ESTIMATED)
def test_other_models_are_re_estimated_each_day(cls):
    y = _returns()
    out, fits = cls().one_step_variance(y, 3)
    assert out.shape == (3,) and (out > 0).all()
    assert fits[0].params and fits[0].params != fits[-1].params


@pytest.mark.parametrize("cls", FIXED)
def test_fixed_recursions_use_only_the_past(cls):
    # nothing estimated: day i of the recursion = forecast from y before day i.
    # The starting values differ slightly (backcast on the days before the
    # test period, see ArchVolatility.estimated), and their weight decays.
    y = _returns()
    out, _ = cls().one_step_variance(y, 3)
    assert out[-1] == pytest.approx(cls()._forecast_variance(y[:-1], 1)[0], rel=1e-4)


def test_student_law_of_arch_models_reaches_the_var():
    model = MIDASHyperbolic()
    model.forecast(_df(_returns()), h=1, freq="B")
    fit = model.fits_["s"]
    assert fit.dist == "t"
    assert tail_factors(fit, 0.01) != tail_factors(VolatilityFit(), 0.01)


def test_smearing_removes_most_of_the_level_bias():
    # Jensen: the shift of log_squares grows with the swings of the variance.
    sim = ZeroMean(volatility=GARCHVol(), distribution=StudentsT(seed=3))
    data = sim.simulate([0.05, 0.1, 0.85, 6], 1500)
    y, true = data["data"].to_numpy(), data["volatility"].to_numpy()[-250:] ** 2
    smeared, fits = ThetaVol().one_step_variance(y, 250)

    class NoSmearing(ThetaVol):
        calibration_days = 10**9  # forces the log_squares shift

    naive = NoSmearing()
    old, _ = naive.one_step_variance(y, 250)
    assert abs(np.mean(smeared / true) - 1) < abs(np.mean(old / true) - 1) / 2
    assert (
        qlike_pointwise(y[-250:], smeared).mean()
        < qlike_pointwise(y[-250:], old).mean()
    )
    assert all("c" in f.params for f in fits)


def test_stochvol_is_calibrated_like_the_true_model():
    """GARCH(1,1) returns with t errors: the one-day-ahead forecasts of
    StochVol (smearing) are on the scale of those of the true GARCH, within
    about 15%. Known limit: with t errors they remain somewhat too high."""
    from arch.univariate import StudentsT, arch_model

    from timecopilot.models.stats import GARCH

    sv, garch = [], []
    for seed in range(3):
        sim = arch_model(None, mean="Zero", vol="GARCH", p=1, q=1, dist="t")
        # arch draws from an unseeded generator of its own: seeded here
        sim.distribution = StudentsT(seed=np.random.default_rng(seed))
        y = sim.simulate([0.02, 0.08, 0.9, 6.0], 1400).data.to_numpy(dtype=float)
        for t in range(1100, 1400, 10):
            sv.append(y[t] ** 2 / StochVol()._forecast_variance(y[:t], 1)[0])
            garch.append(y[t] ** 2 / GARCH()._forecast_variance(y[:t], 1)[0])
    # Seeded data, 90 forecasts: 0.86. StochVol still overestimates the
    # variance of t(6) returns by about 14%; the bound catches a regression
    # back to the old 0.44-0.8 range without claiming perfect calibration.
    assert 0.8 < np.sum(sv) / np.sum(garch) < 1.1


@pytest.mark.parametrize("name", foundation.variance.__all__)
def test_foundation_variance_import_paths(name):
    """Each XVol is in the package, in variance.py and next to its model X."""
    model = getattr(foundation, name.removesuffix("Vol"))
    module = importlib.import_module(model.__module__)
    assert module.__name__ != foundation.__name__
    assert getattr(module, name) is getattr(foundation, name)
    assert getattr(foundation.variance, name) is getattr(foundation, name)
