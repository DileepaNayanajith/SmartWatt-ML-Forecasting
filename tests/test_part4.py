import numpy as np
import pandas as pd
import pytest

from dashboard import replay
from dashboard import results as R
from src import part4_stats as S

FEATURES = ["y_lag_1h", "y_change_1h", "hour_sin", "hour_cos", "is_weekend"]
GOOD = {"y_lag_1h": 0.5, "y_change_1h": -0.2, "hour_sin": 0.0, "hour_cos": 1.0, "is_weekend": 0}


def check(**changes):
    return replay.validate_inputs(pd.Series({**GOOD, **changes}), FEATURES)


def test_valid_inputs_pass_and_negative_change_is_allowed():
    clean, warnings, errors = check()
    assert warnings == [] and errors == [] and clean["y_change_1h"] == -0.2


def test_invalid_inputs_are_blocked_or_set_missing():
    assert check(is_weekend=5)[2] == ["is_weekend must be 0 or 1"]
    assert "hour_sin" in check(hour_sin=0.9)[2][0]
    clean, warnings, errors = check(y_lag_1h=-1.0)
    assert np.isnan(clean["y_lag_1h"]) and errors == [] and "invalid" in warnings[0]
    clean, warnings, errors = check(y_lag_1h="abc")
    assert np.isnan(clean["y_lag_1h"]) and "not a number" in warnings[0]
    assert "every input is missing" in replay.validate_inputs(pd.Series({f: np.nan for f in FEATURES}), FEATURES)[2][0]


def test_holm_matches_hand_calculation():
    # sorted p: 0.01*3=0.03, 0.02*2=0.04, 0.04*1=0.04 (monotone), returned in input order
    np.testing.assert_allclose(S.holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])
    assert S.holm([0.6, 0.5]).max() == 1


def test_dm_test_direction_and_null():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 500)
    assert S.dm_test(base, base)[1] == 1.0                # identical forecasts: no evidence
    stat, p, dbar = S.dm_test(base * 0.5, base)           # half the error everywhere
    assert stat < 0 and dbar < 0 and p < 1e-6


@pytest.mark.skipif(R.read("dm") is None, reason="run python -m src.part4_stats first")
def test_saved_statistics_match_part3_predictions():
    dm = R.read("dm")
    final = S.final_frame()
    stat, p, dbar = S.dm_test((final["SVR (AB, selected)"] - final.actual).to_numpy(),
                              (final.persistence - final.actual).to_numpy())
    row = dm[dm.period.str.startswith("final")].iloc[0]
    assert np.isclose(row.dm_statistic, stat) and np.isclose(row.MAE_difference, dbar)
    # the final-test MAEs equal Part 3's recorded one-time result
    assert np.isclose(row.MAE_model, 0.15334127503385575) and np.isclose(row.MAE_persistence, 0.1882051282051282)
    assert (dm.period.str.startswith("development")).sum() == 8 and dm.p_holm.between(0, 1).all()


def test_comparison_shows_only_models_part3_measured():
    cmp_ = R.model_comparison()
    assert len(cmp_) == 8 and set(cmp_.type) == {"baseline", "ML (40 features)"}
    assert (cmp_.type == "baseline").sum() == 3
