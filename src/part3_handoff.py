"""Adapt the checked-in Part 1/2 handoff without modifying its source files."""
import hashlib
import json
from datetime import timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.evaluate import validate_predictions
from src.models import get_models

DATA_PATH = Path("part1_output/data/processed/hourly_features.csv")
GROUPS_PATH = Path("part1_output/data/processed/feature_groups.json")
NAME_MAP = {"Ridge": "Ridge", "Decision Tree": "DecisionTree",
            "Random Forest": "RandomForest", "Gradient Boosting": "GradientBoosting",
            "SVR": "SVR", "persistence": "Persistence", "yesterday": "Yesterday",
            "last_week": "LastWeek"}
# Upstream convention, not an externally verified timezone: Part 1 models the
# file clock as fixed winter time, with local calendar correction for DST.
FILE_CLOCK = timezone(timedelta(hours=1))
CLOCK_NOTE = ("File clock treated as fixed UTC+01:00 per Part 1 FEATURES.md and "
              "data_quality_log.json; Europe/Brussels calendar includes DST. "
              "Source timezone and interval-boundary semantics remain uncertain.")


def file_clock_index(values):
    index = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    if index.tz is not None:
        raise ValueError("Expected upstream naive file-clock timestamps")
    return index.tz_localize(FILE_CLOCK).tz_convert("UTC")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_metadata(path=DATA_PATH):
    """Read timestamps only; do not load holdout features or target values."""
    clock = pd.read_csv(path, usecols=["target_hour"]).target_hour
    index = file_clock_index(clock)
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Expected sorted unique hourly targets")
    if not index.equals(pd.date_range(index[0], periods=len(index), freq="h")):
        raise ValueError("Expected consecutive hourly records")
    test_count = int(len(index) * .20)  # exactly Part 2's split_data rule
    development_count = len(index) - test_count
    if test_count < 1 or development_count < 4:
        raise ValueError("Insufficient development/test rows")
    manifest = {"simulated": False, "calendar_timezone": "Europe/Brussels",
                "test_start": str(index[development_count]), "test_end": str(index[-1]),
                "development_rows": development_count, "test_rows": test_count,
                "clock_assumption": CLOCK_NOTE, "folds": []}
    for number, (train, validation) in enumerate(TimeSeriesSplit(n_splits=3).split(index[:development_count]), 1):
        manifest["folds"].append({"fold": number, "train_start": str(index[train[0]]),
                                  "train_end": str(index[train[-1]]),
                                  "validation_start": str(index[validation[0]]),
                                  "validation_end": str(index[validation[-1]])})
    return index, manifest


def load_development(path=DATA_PATH):
    index, manifest = split_metadata(path)
    frame = pd.read_csv(path, nrows=manifest["development_rows"])
    frame.index = index[:len(frame)]
    frame = frame.drop(columns="target_hour").rename(columns={"y_kwh": "actual_kwh"})
    if not np.isfinite(frame.to_numpy(dtype=float)).all() or (frame.actual_kwh < 0).any():
        raise ValueError("Nonfinite/negative development data")
    return frame, manifest


def load_holdout(manifest, features, path=DATA_PATH):
    """Explicit loader for final_test_once, never used by development commands."""
    frame = pd.read_csv(path, skiprows=range(1, manifest["development_rows"] + 1))
    frame.index = file_clock_index(frame.pop("target_hour"))
    frame = frame.rename(columns={"y_kwh": "actual_kwh"})
    if len(frame) != manifest["test_rows"] or str(frame.index[0]) != manifest["test_start"]:
        raise ValueError("Holdout boundary/count mismatch")
    return frame[features + ["actual_kwh"]]


def feature_sets(path=GROUPS_PATH):
    groups = json.loads(Path(path).read_text())
    sets = {"A": groups["A"], "AB": groups["A"] + groups["B"],
            "ABC": groups["A"] + groups["B"] + groups["C"],
            "ABCD": sum((groups[key] for key in "ABCD"), [])}
    if len(sets["ABCD"]) != len(set(sets["ABCD"])):
        raise ValueError("Duplicate features")
    if any("rv" in name.lower() or name in groups["E"] for name in sets["ABCD"]):
        raise ValueError("Random controls/airport weather must remain diagnostic only")
    return sets, groups


def tuned_pipelines(path="results/training_results.csv"):
    """Use Part 2's recorded hyperparameters, preserving its estimator factories."""
    recorded = pd.read_csv(path)
    factories = get_models()
    if set(recorded.model) != set(factories) or recorded.model.duplicated().any():
        raise ValueError("Exactly five tuned model records required")
    return {NAME_MAP[row.model]: factories[row.model].set_params(**json.loads(row.best_params))
            for row in recorded.itertuples()}


def prepare_predictions(development, manifest, results=Path("results")):
    """Combine eight aligned outputs; check row IDs, actuals, and baseline lags."""
    frames = [pd.read_csv(results / name) for name in
              ("validation_predictions.csv", "baseline_predictions.csv")]
    frame = pd.concat(frames, ignore_index=True).rename(columns={"predicted_kwh": "pred_kwh"})
    frame["model"] = frame.model.map(NAME_MAP)
    frame["target_timestamp"] = file_clock_index(frame.target_hour)
    # Part 2 row_index is positional in the original chronological dataset.
    if not np.isfinite(frame.row_index).all() or not (frame.row_index == frame.row_index.astype(int)).all():
        raise ValueError("Invalid exported row IDs")
    positions = frame.row_index.astype(int)
    if (positions < 0).any() or (positions >= len(development)).any():
        raise ValueError("Predictions include holdout/out-of-range rows")
    if not np.array_equal(frame.target_timestamp.to_numpy(), development.index[positions].to_numpy()):
        raise ValueError("Exported timestamps disagree with row IDs")
    np.testing.assert_allclose(frame.actual_kwh, development.actual_kwh.iloc[positions], rtol=0, atol=1e-12)
    for name, column in {"Persistence": "y_lag_1h", "Yesterday": "y_lag_24h", "LastWeek": "y_lag_168h"}.items():
        rows = frame[frame.model == name]
        np.testing.assert_allclose(rows.pred_kwh, development[column].iloc[rows.row_index.astype(int)], rtol=0, atol=1e-12)
    frame = validate_predictions(frame[["fold", "target_timestamp", "model", "actual_kwh", "pred_kwh"]], manifest)
    training = []
    for fold in manifest["folds"]:
        train = development.loc[fold["train_start"]:fold["train_end"], ["actual_kwh"]].copy()
        train["fold"] = fold["fold"]
        train.index.name = "target_timestamp"
        training.append(train.reset_index())
    return frame, pd.concat(training, ignore_index=True)
