"""Run Part 3 in explicit stages: validation, experiments, lock, final or refit.

Run from the repository root. Development stages never load final-test targets.
Final is a separate, one-attempt command; refit reproduces only the locked model.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.evaluate import evaluate, metrics, write_report
from src.evaluation_experiments import run_ablations, fold_data, importance, robustness
from src.evaluation_final import lock_selection, final_test_once
from src.part3_handoff import (DATA_PATH, GROUPS_PATH, CLOCK_NOTE, sha256, load_development,
                               load_holdout, feature_sets, tuned_pipelines, prepare_predictions)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False))


def input_hashes():
    paths = [DATA_PATH, GROUPS_PATH, Path("part1_output/docs/FEATURES.md"),
             Path("part1_output/data/processed/data_quality_log.json"),
             *[Path("results") / name for name in ("validation_predictions.csv", "baseline_predictions.csv",
                                                    "training_results.csv", "grid_search_results.csv")],
             *[Path("src") / name for name in ("models.py", "train.py", "baselines.py")]]
    return {path.as_posix(): sha256(path) for path in paths}  # posix keys so Windows matches recorded hashes


def assert_inputs_unchanged(root):
    if input_hashes() != read_json(root / "provenance.json")["input_sha256"]:
        raise ValueError("Upstream inputs changed since validation; use a new development run")


def validation_stage(root):
    development, manifest = load_development()
    predictions, training = prepare_predictions(development, manifest)
    tables, decision = evaluate(predictions, manifest, training)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "splits.json", manifest)
    training.to_csv(root / "training_targets.csv", index=False)
    write_report(tables, decision, root / "validation")
    source_scores = pd.read_csv("results/training_results.csv")
    source_scores.to_csv(root / "validation/part2_parameters_and_refit_cost.csv", index=False)
    provenance = {"simulated": False, "input_sha256": input_hashes(),
                  "part1_commit": "ea7cd0b", "part2_commit": "ea0c217", "clock_note": CLOCK_NOTE,
                  "evaluation_scope": "development only; final-test targets not loaded",
                  "tuning_limitation": "Part 2 tuning and comparison reuse the same development folds; not nested CV"}
    write_json(root / "provenance.json", provenance)
    (root / "environment.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True))
    print(tables["validation_summary"].sort_values("MAE_mean").to_string(index=False), flush=True)


def experiment_stage(root):
    assert_inputs_unchanged(root)
    development, manifest = load_development()
    if manifest != read_json(root / "splits.json"):
        raise ValueError("Fold metadata changed")
    sets, groups = feature_sets()
    pipelines = tuned_pipelines()
    output = root / "experiments"
    output.mkdir(exist_ok=False)
    print("Retraining 5 tuned algorithms × 4 feature sets × 3 expanding folds", flush=True)
    records = run_ablations(development, manifest, pipelines, sets)
    records.to_csv(output / "ablation_fold_scores.csv", index=False)
    summary = records.groupby(["experiment", "model"])[["MAE", "RMSE", "R2", "fit_seconds", "predict_seconds"]].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary = summary.reset_index()
    summary["feature_count"] = summary.experiment.map({key: len(value) for key, value in sets.items()})
    summary = summary.sort_values(["MAE_mean", "RMSE_mean", "feature_count", "model"])
    summary.to_csv(output / "ablation_summary.csv", index=False)
    # Check that rerunning full-feature selected configurations reproduces the
    # teammate exports. Keep any environment differences visible rather than
    # overwriting their measured outputs.
    imported = pd.read_csv(root / "validation/validation_fold_scores.csv")
    reproduced = records[records.experiment == "ABCD"].merge(imported, on=["model", "fold"], suffixes=("_rerun", "_part2"))
    reproduced["MAE_difference"] = reproduced.MAE_rerun - reproduced.MAE_part2
    reproduced.to_csv(output / "part2_reproduction_check.csv", index=False)
    if len(reproduced) != 15 or not np.isfinite(reproduced.MAE_difference).all():
        raise ValueError("Incomplete/nonfinite model reproduction audit")
    write_json(output / "reproduction_note.json", {
        "max_absolute_fold_MAE_difference": float(reproduced.MAE_difference.abs().max()),
        "exact_reproduction_at_1e_8": bool(reproduced.MAE_difference.abs().max() <= 1e-8),
        "note": "Source package versions were not supplied. Differences are observed, cause unverified. "
                "Original Part 2 exports are preserved; all optimization candidates use the same recorded local environment."})
    best = summary.iloc[0]
    selection = {"simulated": False, "selected_model": best.model,
                 "feature_set": best.experiment, "features": sets[best.experiment],
                 "parameters": pipelines[best.model].get_params()["model"].get_params(),
                 "selected_baseline": read_json(root / "validation/selection.json")["selected_baseline"],
                 "validation_MAE_mean": float(best.MAE_mean), "validation_RMSE_mean": float(best.RMSE_mean),
                 "criterion": "equal-fold mean MAE, then RMSE, feature count, model name",
                 "candidate_scope": "5 Part 2 tuned algorithms × A/AB/ABC/ABCD; frozen Part 2 hyperparameters",
                 "status": "development-selected configuration; holdout not evaluated"}
    write_json(output / "selection.json", selection)
    features = sets[best.experiment]
    selected = pipelines[best.model]
    importance_records, robustness_records, selected_predictions = [], [], []
    temperatures = [name for name in features if name.startswith("T") or name == "indoor_T_change_1h"]
    humidities = [name for name in features if name.startswith("RH_") or name == "indoor_RH_change_1h"]
    # If a history-only configuration wins, sensor scenarios are explicitly
    # inapplicable; energy-input outages still test its real dependency.
    missing = {"energy_history": [name for name in groups["A"] if name in features]}
    delayed = {"energy_history": missing["energy_history"]}
    if temperatures: missing["temperature"] = temperatures
    if humidities: missing["humidity"] = humidities
    sensors = temperatures + humidities
    if sensors:
        missing["multiple_sensors"] = sensors
        delayed["local_environment"] = sensors
    applicability = {"temperature": bool(temperatures), "humidity": bool(humidities),
                     "multiple_sensors": bool(sensors),
                     "airport_weather": "not a primary feature; excluded by Part 1"}
    write_json(output / "robustness_settings.json", {"seed": 42, "missing_fraction": .1,
               "delay_hours": 1, "missing_groups": missing, "delayed_groups": delayed,
               "applicability": applicability})
    for fold, xt, yt, xv, yv in fold_data(development, manifest, features):
        fitted = clone(selected).fit(xt, yt)
        predicted = fitted.predict(xv)
        previous = records[(records.model == best.model) & (records.experiment == best.experiment) & (records.fold == fold)].iloc[0]
        np.testing.assert_allclose(metrics(yv, predicted)["MAE"], previous.MAE, rtol=0, atol=1e-10)
        importance_records.append(importance(fitted, xv, yv).assign(fold=fold))
        robustness_records.append(robustness(fitted, xt, xv, yv, missing, delayed).assign(
            fold=fold, model=best.model, feature_set=best.experiment, role="selected"))
        selected_predictions.append(pd.DataFrame({"fold": fold, "target_timestamp": xv.index,
                                                "model": best.model, "actual_kwh": yv.to_numpy(), "pred_kwh": predicted}))
    importance_table = pd.concat(importance_records, ignore_index=True)
    importance_table.to_csv(output / "permutation_importance_by_fold.csv", index=False)
    # Sensor-outage reference: the selected history/calendar model has no
    # temperature/humidity inputs. Evaluate a full-feature reference as well,
    # without using these diagnostics to change the selected configuration.
    reference_features = sets["ABCD"]
    temp = [name for name in groups["C"] if name.startswith("T") or name == "indoor_T_change_1h"]
    humidity = [name for name in groups["C"] if name.startswith("RH_") or name == "indoor_RH_change_1h"]
    for fold, xt, yt, xv, yv in fold_data(development, manifest, reference_features):
        fitted = clone(pipelines["RandomForest"]).fit(xt, yt)
        result = robustness(fitted, xt, xv, yv,
                            {"temperature": temp, "humidity": humidity, "multiple_sensors": temp + humidity},
                            {"local_environment": groups["C"]})
        robustness_records.append(result.assign(fold=fold, model="RandomForest", feature_set="ABCD", role="sensor_reference"))
    pd.concat(robustness_records, ignore_index=True).to_csv(output / "robustness_by_fold.csv", index=False)
    optimized = pd.concat(selected_predictions, ignore_index=True)
    optimized.to_csv(output / "selected_validation_predictions.csv", index=False)
    # Reuse the report engine to compare the optimized candidate with the same
    # three baselines, while keeping all other full-feature models as context.
    original, training = prepare_predictions(development, manifest)
    original = original[original.model != best.model]
    optimized_tables, _ = evaluate(pd.concat([original, optimized], ignore_index=True), manifest, training)
    write_report(optimized_tables, {**selection, "status": "optimized validation comparison; not final-test performance"},
                 output / "selected_validation")
    plot_experiments(output)
    print(summary.head().to_string(index=False), flush=True)


def plot_experiments(output):
    """Render saved development evidence without repeating model experiments."""
    summary = pd.read_csv(output / "ablation_summary.csv")
    chart = summary.pivot(index="experiment", columns="model", values="MAE_mean").reindex(["A", "AB", "ABC", "ABCD"])
    ax = chart.plot.bar(figsize=(10, 4))
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.ylabel("Mean validation MAE (kWh)")
    plt.title("Feature ablations: real development data")
    plt.tight_layout(); plt.savefig(output / "ablation_comparison.png"); plt.close()
    importance_table = pd.read_csv(output / "permutation_importance_by_fold.csv")
    selected = read_json(output / "selection.json")
    top = importance_table.groupby("feature").MAE_increase_mean.mean().sort_values().tail(15)
    top.plot.barh(figsize=(9, 6))
    plt.xlabel("Validation MAE increase after permutation (kWh)")
    plt.title(f"{selected['selected_model']}: mean feature reliance across 3 folds")
    plt.tight_layout(); plt.savefig(output / "permutation_importance.png"); plt.close()
    records = pd.read_csv(output / "robustness_by_fold.csv")
    records["label"] = records.model + " " + records.feature_set + " | " + records.scenario.str.replace("_", " ")
    robustness_table = records.groupby("label").MAE.mean().sort_values()
    robustness_table.plot.barh(figsize=(11, 5))
    plt.xlabel("Mean validation MAE (kWh)")
    plt.title("Robustness: fixed fitted models, degraded validation inputs")
    plt.tight_layout(); plt.savefig(output / "robustness.png"); plt.close()


def lock_stage(root):
    assert_inputs_unchanged(root)
    development, manifest = load_development()
    selection_path = root / "experiments/selection.json"
    selection = read_json(selection_path)
    estimator = tuned_pipelines()[selection["selected_model"]]
    features = selection["features"]
    provenance = {"input_sha256": input_hashes(), "selection_sha256": sha256(selection_path),
                  "validation_summary_sha256": sha256(root / "experiments/ablation_summary.csv")}
    contract = {"target": "energy during target hour H, kWh", "forecast_issue": "start of H",
                "availability": "all features use completed hours strictly before H",
                "features": features, "clock_note": CLOCK_NOTE,
                "groups": read_json(GROUPS_PATH),
                "units": "energy lags/rolling summaries kWh; lighting Wh; temperature Celsius; RH percent",
                "calendar_timezone": "Europe/Brussels"}
    lock_selection(root / "selection_lock.json", selection=selection, estimator=estimator,
                   features=features, development_end=str(development.index[-1]),
                   test_start=manifest["test_start"], data_provenance=provenance,
                   feature_contract=contract)
    print("Configuration locked. Final-test targets have not been loaded.", flush=True)


def final_stage(root):
    assert_inputs_unchanged(root)
    lock = read_json(root / "selection_lock.json")
    selection = lock["selection"]
    features = lock["features"]
    estimator = tuned_pipelines()[selection["selected_model"]]
    development, manifest = load_development()
    baseline_column = {"Persistence": "y_lag_1h", "Yesterday": "y_lag_24h", "LastWeek": "y_lag_168h"}[selection["selected_baseline"]]
    # The callback is the only place this command loads holdout values. Baseline
    # and selected-model predictions use that same load, on exactly the same rows.
    holdout = {}
    def loader():
        frame = load_holdout(manifest, list(dict.fromkeys(features + [baseline_column])))
        holdout["baseline"] = frame[baseline_column].copy()
        holdout["actual"] = frame.actual_kwh.copy()
        return frame[features + ["actual_kwh"]]
    scores = final_test_once(root / "selection_lock.json", root / "final", estimator,
                             development[features + ["actual_kwh"]], loader)
    baseline_scores = metrics(holdout["actual"], holdout["baseline"])
    improvement = (100 * (baseline_scores["MAE"] - scores["MAE"]) / baseline_scores["MAE"]
                   if baseline_scores["MAE"] else None)
    write_json(root / "final/baseline_comparison.json", {"model": selection["selected_model"],
               "baseline": selection["selected_baseline"], "model_scores": scores,
               "baseline_scores": baseline_scores, "MAE_improvement_pct": improvement,
               "selection": "fixed on validation; no test-set reselection"})
    predictions = pd.read_csv(root / "final/final_test_predictions.csv", index_col=0)
    predictions.index = pd.to_datetime(predictions.index, utc=True)
    predictions["baseline_pred_kwh"] = holdout["baseline"].to_numpy()
    predictions.to_csv(root / "final/final_test_predictions.csv")
    diagnostic_rows = []
    local = predictions.index.tz_convert("Europe/Brussels")
    threshold = float(development.actual_kwh.quantile(.9))
    for name, column in ((selection["selected_model"], "pred_kwh"),
                         (selection["selected_baseline"], "baseline_pred_kwh")):
        groups = [("all", "all", np.ones(len(predictions), dtype=bool)),
                  ("high_consumption", "all", predictions.actual_kwh.to_numpy() >= threshold)]
        groups += [("hour", str(hour), local.hour == hour) for hour in sorted(set(local.hour))]
        groups += [("weekday", str(day), local.dayofweek == day) for day in sorted(set(local.dayofweek))]
        for kind, value, mask in groups:
            group = predictions.loc[mask]
            if len(group):
                diagnostic_rows.append({"model": name, "group": kind, "value": value,
                                        "bias_kwh": float((group[column]-group.actual_kwh).mean()),
                                        **metrics(group.actual_kwh, group[column])})
    pd.DataFrame(diagnostic_rows).to_csv(root / "final/error_analysis.csv", index=False)
    write_json(root / "final/high_consumption_threshold.json", {"quantile": .9,
               "threshold_kwh": threshold, "source": "full development targets only"})
    predictions[["actual_kwh", "pred_kwh", "baseline_pred_kwh"]].plot(figsize=(12, 4))
    plt.ylabel("kWh"); plt.title("Untouched chronological final test — one evaluation")
    plt.tight_layout(); plt.savefig(root / "final/actual_predicted.png"); plt.close()
    ax = predictions.plot.scatter(x="actual_kwh", y="pred_kwh", alpha=.4)
    limit = max(predictions.actual_kwh.max(), predictions.pred_kwh.max())
    ax.plot([0, limit], [0, limit], "k--"); plt.title("Final-test actual vs predicted (kWh)")
    plt.tight_layout(); plt.savefig(root / "final/scatter.png"); plt.close()
    write_json(root / "final/artifact_sha256.json", {"smartwatt_final.joblib": sha256(root / "final/smartwatt_final.joblib")})
    print(json.dumps({"model": scores, "locked_baseline": baseline_scores,
                      "MAE_improvement_pct": improvement}, indent=2), flush=True)


def refit_stage(root, output):
    """Recreate the locked deployment pipeline without reading/scoring holdout."""
    assert_inputs_unchanged(root)
    lock = read_json(root / "selection_lock.json")
    development, _ = load_development()
    estimator = tuned_pipelines()[lock["selection"]["selected_model"]]
    if joblib.hash(estimator) != lock["estimator_hash"]:
        raise ValueError("Estimator configuration changed")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fitted = clone(estimator).fit(development[lock["features"]], development.actual_kwh)
    joblib.dump(fitted, output)
    shutil.copyfile(root / "selection_lock.json", output.with_suffix(".metadata.json"))
    print(f"Saved development-only refit at {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validation", "experiments", "lock", "final", "refit"])
    parser.add_argument("--run", type=Path, default=Path("results/part3"))
    parser.add_argument("--model-output", default="models/smartwatt_final.joblib")
    args = parser.parse_args()
    if args.stage == "refit":
        refit_stage(args.run, args.model_output)
    else:
        {"validation": validation_stage, "experiments": experiment_stage,
         "lock": lock_stage, "final": final_stage}[args.stage](args.run)


if __name__ == "__main__":
    main()
