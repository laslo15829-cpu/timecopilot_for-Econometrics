from types import SimpleNamespace

import numpy as np
import pandas as pd

from timecopilot import Design
from timecopilot.evaluation import estimation, mean
from timecopilot.models.econometrics import ARDL
from timecopilot.models.utils.forecaster import INFERENCE_COLUMNS, Forecaster


class _Estimator(Forecaster):
    """A non-forecasting estimator that records the design it receives."""

    forecasts = False
    needs_design = True
    alias = "Estimator"

    def estimate(self, df, h, freq=None, design=None):
        self.seen = design
        return pd.DataFrame(
            [("a", design.treatment, 1.0, 0.1, 0.01, "coefficient")],
            columns=INFERENCE_COLUMNS,
        )


def _data():
    ds = pd.date_range("2000-01-01", periods=40, freq="MS")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {"unique_id": "a", "ds": ds, "y": rng.normal(size=40), "d": rng.normal(size=40)}
    )


def test_design_reaches_the_estimator_and_others_ignore_it():
    design = Design(treatment="d", cluster="unique_id")
    est = _Estimator()
    table, notes, _ = estimation.estimate_models(
        _data(), 1, "MS", [est, ARDL()], design
    )
    assert est.seen is design
    assert set(table["model"]) == {"Estimator", "ARDL"}


def test_non_forecasting_estimators_are_left_out_of_the_comparison():
    dataset = SimpleNamespace(df=_data().drop(columns="d"), seasonality=1)
    kept, note = mean.usable(dataset, [_Estimator(), ARDL()])
    assert [m.alias for m in kept] == ["ARDL"]
    assert "Estimator" in note and "do not forecast" in note
