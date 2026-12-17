"""Readers for the measured result files shown by the dashboard (Part 4).

Every number on the dashboard comes from one of these files. A reader returns None when its file
is missing, so the page can say so instead of showing an invented value.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results/part3"
FILES = {
    "validation_summary": P3 / "validation/validation_summary.csv",
    "validation_folds": P3 / "validation/validation_fold_scores.csv",
    "ablation": P3 / "experiments/ablation_summary.csv",
    "ablation_folds": P3 / "experiments/ablation_fold_scores.csv",
    "importance": P3 / "experiments/permutation_importance_by_fold.csv",
    "robustness": P3 / "experiments/robustness_by_fold.csv",
    "selected_hourly": P3 / "experiments/selected_validation/hourly_errors.csv",
    "grid": ROOT / "results/grid_search_results.csv",
    "final_predictions": P3 / "final/final_test_predictions.csv",
    "final_errors": P3 / "final/error_analysis.csv",
    "dm": ROOT / "results/part4/dm_tests.csv",
    "bootstrap": ROOT / "results/part4/bootstrap_mae.csv",
    "stats_settings": ROOT / "results/part4/settings.json",
    "quality_log": ROOT / "part1_output/data/processed/data_quality_log.json",
    "environment": P3 / "environment.txt",
    "selection_lock": P3 / "selection_lock.json",
}
# Part 3 names -> display names (40-feature Part 2 configurations unless stated)
NAMES = {"DecisionTree": "Decision Tree", "GradientBoosting": "Gradient Boosting", "RandomForest": "Random Forest",
         "Ridge": "Ridge", "SVR": "SVR", "Persistence": "Persistence", "Yesterday": "Yesterday",
         "LastWeek": "Last week"}
BASELINES = {"Persistence", "Yesterday", "Last week"}
FEATURE_SETS = {"A": "A: energy history (14)", "AB": "A+B: + calendar (17)",
                "ABC": "A+B+C: + environment (38)", "ABCD": "A+B+C+D: + lighting (40)"}


def source(key):
    """Repository-relative path of a result file, for captions."""
    return FILES[key].relative_to(ROOT).as_posix()


def read(key):
    path = FILES[key]
    if not path.exists():
        return None
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return path.read_text()


def model_comparison():
    """Development-validation scores of 5 algorithms (40 features) and 3 baselines, one row each."""
    df = read("validation_summary")
    if df is None:
        return None
    df = df.assign(model=df["model"].map(NAMES))
    df.insert(1, "type", df["model"].map(lambda m: "baseline" if m in BASELINES else "ML (40 features)"))
    return df.sort_values("MAE_mean").reset_index(drop=True)


def ablation():
    df = read("ablation")
    if df is None:
        return None
    return df.assign(model=df["model"].map(NAMES), feature_set=df["experiment"].map(FEATURE_SETS))


def fold_learning_curve():
    """Validation MAE by expanding fold (training rows grow 625 -> 1,249 -> 1,873)."""
    folds = read("ablation_folds")
    if folds is None:
        return None
    train_rows = {1: 625, 2: 1249, 3: 1873}
    return folds.assign(model=folds["model"].map(NAMES), feature_set=folds["experiment"].map(FEATURE_SETS),
                        train_rows=folds["fold"].map(train_rows))


def importance():
    df = read("importance")
    if df is None:
        return None
    return (df.groupby("feature")["MAE_increase_mean"].agg(["mean", "std"]).reset_index()
            .sort_values("mean", ascending=False))


def hyperparameters():
    """Part 2 grid search: mean validation MAE per model and parameter combination."""
    g = read("grid")
    if g is None:
        return None
    g = g.assign(parameters=g["parameters"].map(lambda s: ", ".join(
        f"{k.replace('model__', '')}={v}" for k, v in json.loads(s).items())))
    out = g.groupby(["model", "parameters"])[["mae_kwh", "rmse_kwh", "r2", "fit_seconds"]].mean().reset_index()
    out["rank_in_model"] = out.groupby("model")["mae_kwh"].rank(method="min").astype(int)
    return out.sort_values(["model", "mae_kwh"])
