from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import build_diagnostics, build_features, local_clock, ml_ready
from src.preprocessing import RAW_PATH, load_raw, to_hourly

P = Path("part1_output/data/processed")


def committed(name):
    first = pd.read_csv(P / name, nrows=0).columns[0]
    return pd.read_csv(P / name, parse_dates=[first]).set_index(first)


def same(a, b):
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_freq=False, atol=1e-9)


@pytest.fixture(scope="module")
def hourly():
    return committed("hourly_clean.csv")


def test_features_rebuild_exactly_from_hourly_table(hourly):
    features = build_features(hourly)
    same(features, committed("hourly_features_all_rows.csv"))
    same(ml_ready(features), committed("hourly_features.csv"))
    same(build_diagnostics(hourly).loc[ml_ready(features).index], committed("diagnostic_features.csv"))


def test_ml_ready_rows_and_split_boundary(hourly):
    ml = ml_ready(build_features(hourly))
    assert len(ml) == 3121 and ml.shape[1] == 41
    assert str(ml.index[0]) == "2016-01-18 17:00:00"
    assert str(ml.index[2497]) == "2016-05-01 18:00:00"   # first final-test hour used by Parts 2-4


def test_no_feature_of_hour_h_uses_hour_h(hourly):
    i = len(hourly) // 2
    base = build_features(hourly).drop(columns="y_kwh")
    for col in ["y_kwh", "T1", "RH_1", "lights_wh"]:
        bumped = hourly.copy()
        bumped.iloc[i, bumped.columns.get_loc(col)] += 100
        new = build_features(bumped).drop(columns="y_kwh")
        np.testing.assert_allclose(new.iloc[i], base.iloc[i], equal_nan=True)   # row H untouched
        assert not np.allclose(new.iloc[i + 1], base.iloc[i + 1], equal_nan=True)  # H+1 sees it


def test_gap_in_hourly_index_is_rejected(hourly):
    with pytest.raises(ValueError):
        build_features(hourly.drop(hourly.index[100]))


def test_local_clock_moves_one_hour_at_dst():
    idx = pd.DatetimeIndex(["2016-03-27 01:00", "2016-03-27 02:00"])
    assert list(local_clock(idx).hour) == [1, 3]


def test_to_hourly_sums_energy_and_blanks_incomplete_hours():
    times = pd.date_range("2016-01-11 17:00", periods=13, freq="10min")
    raw = pd.DataFrame({c: 1.0 for c in ["lights"] + [f"T{i}" for i in range(1, 10)]
                        + [f"RH_{i}" for i in range(1, 10)]
                        + ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint", "rv1", "rv2"]},
                       index=times)
    raw.insert(0, "Appliances", 60.0)
    hourly = to_hourly(raw)
    assert hourly["y_kwh"].iloc[0] == pytest.approx(0.36)       # 6 x 60 Wh / 1000
    assert hourly["lights_wh"].iloc[0] == 6.0
    assert hourly["n_readings"].tolist() == [6, 6, 1]
    assert hourly.iloc[2].drop("n_readings").isna().all()       # incomplete hour never imputed


@pytest.mark.skipif(not RAW_PATH.exists(), reason="raw UCI file not present (data/raw is git-ignored)")
def test_raw_rebuilds_hourly_table(hourly):
    same(to_hourly(load_raw()), hourly)
