"""Forecast replay logic for the SmartWatt dashboard (Part 4).

Kept separate from the Streamlit page so it can be tested without a browser.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "part1_output/data/processed/hourly_features.csv"
MODEL_PATH = ROOT / "models/smartwatt_final.joblib"
METADATA_PATH = ROOT / "models/smartwatt_final.metadata.json"
SPLITS_PATH = ROOT / "results/part3/splits.json"
FINAL_DIR = ROOT / "results/part3/final"
REFIT_COMMAND = ("python -m src.part3 refit --run results/part3 "
                 "--model-output models/smartwatt_final.joblib")

# Energy-history inputs (group A, kWh); the rest of the 17 are calendar inputs.
ENERGY_PREFIX = "y_"


def load_features():
    """Part 1 hourly table. target_hour is the house file clock (UTC+01:00)."""
    df = pd.read_csv(DATA_PATH, parse_dates=["target_hour"])
    df = df.sort_values("target_hour").reset_index(drop=True)
    splits = json.loads(SPLITS_PATH.read_text())
    df["period"] = "development"
    df.loc[splits["development_rows"]:, "period"] = "final test"
    return df


def load_model():
    """Return (pipeline, metadata), or (None, None) if the model has not been rebuilt."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        return None, None
    return joblib.load(MODEL_PATH), json.loads(METADATA_PATH.read_text())


def prepare_inputs(df, features, missing=(), delayed=False):
    """Build the model input table for the rows in df.

    missing: feature names to blank out (simulated sensor/data outage).
    delayed: energy history arrives one hour late, so use the previous row's values.
    Returns (X, notes) where notes lists what was changed for each row.
    """
    X = df[features].astype(float).copy()
    notes = []
    if delayed:
        energy = [f for f in features if f.startswith(ENERGY_PREFIX)]
        X[energy] = X[energy].shift(1)  # first row of the table has no earlier hour -> missing
        notes.append("energy history delayed by 1 hour")
    # Invalid values (negative energy, inf) are treated like missing data.
    energy_cols = [f for f in features if f.startswith(ENERGY_PREFIX) and "change" not in f]
    invalid = pd.DataFrame(np.isinf(X.to_numpy()), index=X.index, columns=X.columns)
    invalid[energy_cols] |= X[energy_cols] < 0
    if invalid.any().any():
        notes.append(f"{int(invalid.sum().sum())} invalid value(s) treated as missing")
    X = X.mask(invalid)
    for name in missing:
        X[name] = np.nan
    if len(missing):
        notes.append(f"{len(missing)} input(s) missing")
    return X, notes


def predict(model, X):
    """Missing values are filled by the pipeline's own training-median imputer,
    the same way they were handled in training."""
    return model.predict(X)


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    if len(actual) == 0:
        return {"MAE": None, "RMSE": None, "R2": None, "n": 0}
    err = predicted - actual
    ss_tot = ((actual - actual.mean()) ** 2).sum()
    r2 = None if len(actual) < 2 or ss_tot == 0 else float(1 - (err ** 2).sum() / ss_tot)
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
            "R2": r2, "n": int(len(actual))}


def read_final_results():
    """Part 3's measured one-time final-test results (never recomputed here)."""
    out = {}
    for name in ("final_test_metrics", "baseline_comparison", "high_consumption_threshold"):
        path = FINAL_DIR / f"{name}.json"
        out[name] = json.loads(path.read_text()) if path.exists() else None
    path = FINAL_DIR / "error_analysis.csv"
    out["error_analysis"] = pd.read_csv(path) if path.exists() else None
    return out
