"""Validate the frozen Part 1 handover without needing the git-ignored raw CSV.

From repository root: python -m src.part1_verify
Use --output results/part1/handover_verification.json to save a report.
This verifier does not modify the processed data or fit any model.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.features import build_diagnostics, build_features, ml_ready
from src.preprocessing import RAW_PATH, load_raw, to_hourly, audit_raw

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "part1_output/data/processed"
DEV_ROWS, TEST_ROWS = 2497, 624
EXPECTED_HASHES = {
    "part1_output/data/processed/hourly_clean.csv": "3f8db37c8086772a0a9671c059b21be3e21548f767937f0733819a666b46e187",
    "part1_output/data/processed/hourly_features_all_rows.csv": "3081f8254fcdfbb85e82e08ec1f36e7cf84f4f23af3e8b810179b312b45b07fb",
    "part1_output/data/processed/hourly_features.csv": "26f95277f1ccd1bf52e2c2e6065b9e0f242e3f5ffe49b6c2c250861e7187990e",
    "part1_output/data/processed/diagnostic_features.csv": "7d0b635ac14350b7999c976c3fb5bfc934161d73cf8915ec1f398a23c4e4e747",
    "part1_output/data/processed/feature_groups.json": "9d967d11b29455184c4ef4d83d753a4404771d0cd34bd65c6bc24f6469687428",
    "part1_output/data/processed/data_quality_log.json": "796fec9d87f12dca20071987074674998eed8ad269f6a8f97f1c38879f45480f",
    "part1_output/docs/FEATURES.md": "abb11dc8de728c64110be3195fa7d45c3dd67a19954480b6e9ab64d3c7687fd3",
}
RAW_SHA256 = "2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d"


def read_table(name):
    return pd.read_csv(PROCESSED / name, index_col=0, parse_dates=[0])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same_frame(actual, expected):
    # Compare timestamps, order, columns, missingness and numerical values.
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False,
                                  check_freq=False, atol=1e-9, rtol=0)


def check_hashes(root=ROOT):
    actual = {path: hashlib.sha256((root / path).read_bytes()).hexdigest()
              for path in EXPECTED_HASHES}
    require(actual == EXPECTED_HASHES, "Frozen Part 1 artifact changed; review before downstream use.")
    return actual


def validate_contract(hourly, ml, diagnostic, groups):
    primary = [name for key in "ABCD" for name in groups[key]]
    require([len(groups[key]) for key in ("A", "B", "C", "D", "E", "RV")] ==
            [14, 3, 21, 2, 6, 2], "Feature group counts changed.")
    require(len(set(primary)) == 40, "Duplicated primary feature.")
    require(list(ml.columns) == ["y_kwh"] + primary, "Primary columns/order changed.")
    require(list(diagnostic.columns) == groups["E"] + groups["RV"],
            "Unexpected diagnostic columns.")
    require(not set(primary).intersection(diagnostic.columns), "Diagnostic leakage.")
    for table in (hourly, ml, diagnostic):
        require(table.index.is_unique and table.index.is_monotonic_increasing,
                "Timestamp index must be ordered and unique.")
        require(table.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all(),
                "Hourly index has gaps.")
    require(ml.index.equals(diagnostic.index), "Diagnostic target hours misaligned.")
    require(len(hourly) == 3290 and len(ml) == DEV_ROWS + TEST_ROWS, "Row counts changed.")
    require(ml.index.equals(hourly.index[168:-1]), "Warm-up/incomplete-hour alignment changed.")
    require(np.isfinite(ml.to_numpy()).all(), "Non-finite primary values.")
    require(np.isfinite(diagnostic.to_numpy()).all(), "Non-finite diagnostic values.")
    require((ml["y_kwh"] >= 0).all(), "Negative target.")
    require(hourly["n_readings"].iloc[:-1].eq(6).all()
            and hourly["n_readings"].iloc[-1] == 1
            and hourly.iloc[-1].drop("n_readings").isna().all(),
            "Incomplete hour was not excluded safely.")
    require(str(ml.index[DEV_ROWS]) == "2016-05-01 18:00:00", "Locked test start changed.")


def verify_formulas(hourly, features, indices):
    """Independent row-by-row formula checks on selected development hours."""
    for i in indices:
        h = hourly.iloc[i]
        prior, earlier = hourly.iloc[i-1], hourly.iloc[i-2]
        row = features.iloc[i]
        expected = {"y_kwh": h.y_kwh}
        for k in (1, 2, 3, 6, 12, 24, 168):
            expected[f"y_lag_{k}h"] = hourly["y_kwh"].iloc[i-k]
        for w in (3, 6, 24):
            history = hourly["y_kwh"].iloc[i-w:i]
            expected[f"y_roll_mean_{w}h"] = history.mean()
            expected[f"y_roll_std_{w}h"] = history.std(ddof=1)
        expected["y_change_1h"] = prior.y_kwh - earlier.y_kwh
        t = hourly.index[i]
        local = t + pd.Timedelta(hours=int(t >= pd.Timestamp("2016-03-27 02:00")))
        expected.update(hour_sin=np.sin(2*np.pi*local.hour/24),
                        hour_cos=np.cos(2*np.pi*local.hour/24),
                        is_weekend=float(local.dayofweek >= 5))
        indoor = [k for k in range(1, 10) if k != 6]
        for k in range(1, 10):
            for c in (f"T{k}", f"RH_{k}"):
                expected[f"{c}_lag_1h"] = prior[c]
        for key, columns in [("indoor_T", [f"T{k}" for k in indoor]),
                             ("indoor_RH", [f"RH_{k}" for k in indoor]),
                             ("T6", ["T6"])]:
            expected[f"{key}_change_1h"] = prior[columns].mean() - earlier[columns].mean()
        expected["lights_lag_1h_wh"] = prior.lights_wh
        expected["lights_change_1h_wh"] = prior.lights_wh - earlier.lights_wh
        require(set(expected) == set(row.index), "Independent formula coverage is incomplete.")
        np.testing.assert_allclose(row.to_numpy(float),
                                   [expected[c] for c in row.index], atol=1e-9, rtol=0)


def prefix_invariance(hourly, features, cuts):
    """Modify all measured columns at/after a forecast origin.

    All primary features at and before that origin must remain unchanged.
    Only development feature rows are compared, never final-test target values.
    """
    for i in cuts:
        changed = hourly.copy()
        cols = [c for c in hourly if c != "n_readings"]
        changed.loc[changed.index[i]:, cols] += 123.0
        rebuilt = build_features(changed).drop(columns="y_kwh")
        same_frame(rebuilt.iloc[:i+1], features.drop(columns="y_kwh").iloc[:i+1])
        # Positive control: perturbation really affects the next-hour lag.
        require(not np.isclose(rebuilt["y_lag_1h"].iloc[i+1],
                               features["y_lag_1h"].iloc[i+1]),
                "Perturbation did not affect the next hour.")


def fold_metadata(ml):
    dev = ml.iloc[:DEV_ROWS]
    rows = []
    for fold, (tr, va) in enumerate(TimeSeriesSplit(n_splits=3, test_size=624).split(dev), 1):
        a, b = dev.iloc[tr], dev.iloc[va]
        require(a.index[-1] + pd.Timedelta(hours=1) == b.index[0],
                "Non-chronological validation.")
        rows.append({"fold": fold, "train_rows": len(a), "validation_rows": len(b),
                     "train_end_file_clock": str(a.index[-1]),
                     "validation_start_file_clock": str(b.index[0]),
                     "validation_end_file_clock": str(b.index[-1]),
                     "train_target_mean_kwh": round(float(a.y_kwh.mean()), 6),
                     "validation_target_mean_kwh": round(float(b.y_kwh.mean()), 6),
                     "train_target_p90_kwh": round(float(a.y_kwh.quantile(.9)), 6),
                     "validation_target_p90_kwh": round(float(b.y_kwh.quantile(.9)), 6)})
    return rows


def verify():
    hashes = check_hashes()
    hourly, all_rows, ml, diagnostic = (read_table(name) for name in
        ("hourly_clean.csv", "hourly_features_all_rows.csv", "hourly_features.csv",
         "diagnostic_features.csv"))
    groups = json.loads((PROCESSED / "feature_groups.json").read_text())
    validate_contract(hourly, ml, diagnostic, groups)
    rebuilt = build_features(hourly)
    same_frame(rebuilt, all_rows)
    same_frame(ml_ready(rebuilt), ml)
    same_frame(build_diagnostics(hourly).loc[ml.index], diagnostic)
    # First eligible row, first rows of validation folds, DST transition, last
    # development row. These are predetermined boundaries, not selected by errors.
    cuts = sorted({168, 168+625, 168+1249, 168+1873, 168+DEV_ROWS-1,
                   hourly.index.get_loc("2016-03-27 02:00:00")})
    verify_formulas(hourly, rebuilt, cuts)
    prefix_invariance(hourly, rebuilt, cuts)
    folds = fold_metadata(ml)
    raw_path = ROOT / RAW_PATH
    if raw_path.exists():
        require(hashlib.sha256(raw_path.read_bytes()).hexdigest() == RAW_SHA256,
                "Unexpected raw file fingerprint.")
        raw = load_raw(raw_path)
        audit_raw(raw)
        same_frame(to_hourly(raw), hourly)
        raw_status = "passed (raw hash, audit and hourly rebuild)"
    else:
        raw_status = "not run (git-ignored raw UCI CSV not available)"
    return {
        "status": "passed", "frozen_artifact_sha256": hashes,
        "checks": {"artifact_hashes": len(hashes), "schema_and_hourly_alignment": "passed",
                   "recreated_feature_tables": 3, "independent_formula_rows": len(cuts),
                   "prefix_invariance_origins": len(cuts), "chronological_folds": len(folds)},
        "raw_to_hourly": raw_status, "development_rows": DEV_ROWS, "final_test_rows": TEST_ROWS,
        "final_test_start_file_clock": str(ml.index[DEV_ROWS]),
        "final_test_usage": "integrity checks and timestamp boundary only; no EDA or model selection",
        "development_fold_target_summary": folds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    result = json.dumps(verify(), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
