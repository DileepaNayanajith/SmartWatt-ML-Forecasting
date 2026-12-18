"""Statistical comparison of forecasts against Persistence (Part 4).

Computed here, in Part 4, from prediction files Part 3 already saved; Part 3 itself did not run
these tests. Nothing is refitted and no new predictions are made.
    python -m src.part4_stats
Writes results/part4/{dm_tests.csv, bootstrap_mae.csv, settings.json}.

- Diebold-Mariano test on absolute-error loss, two-sided, Newey-West (Bartlett) long-run variance
  with HAC_LAG lags (hourly errors are autocorrelated across the day), Harvey-Leybourne-Newbold
  small-sample correction, p-value from Student t with n-1 df.
- Holm step-down correction across the development-validation family.
- 95% moving-block bootstrap (blocks of BLOCK hours keep daily dependence) for each model's MAE
  and for MAE(model) - MAE(Persistence).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

VALIDATION = Path("results/part3/validation/validation_predictions_checked.csv")
SELECTED = Path("results/part3/experiments/selected_validation_predictions.csv")
FINAL = Path("results/part3/final/final_test_predictions.csv")
OUT = Path("results/part4")
HAC_LAG, BLOCK, RESAMPLES, SEED, ALPHA = 24, 24, 2000, 42, 0.05


def dm_test(err_model, err_base, lag=HAC_LAG):
    """Returns (statistic, p_value, mean loss differential). Negative statistic = model better."""
    d = np.abs(err_model) - np.abs(err_base)
    n, dbar = len(d), d.mean()
    dc = d - dbar
    lrv = dc @ dc / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    if lrv <= 0:
        return 0.0, 1.0, float(dbar)
    stat = dbar / np.sqrt(lrv / n) * np.sqrt((n - 1) / n)  # HLN correction for 1-step forecasts
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1)), float(dbar)


def holm(p_values):
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1)
    return out


def block_indices(n, rng, resamples=RESAMPLES, block=BLOCK):
    starts = rng.integers(0, n - block + 1, size=(resamples, -(-n // block)))
    return (starts[:, :, None] + np.arange(block)).reshape(resamples, -1)[:, :n]


def ci(values):
    return np.percentile(values, [2.5, 97.5])


def compare(frame, label, period, rng):
    """frame: columns actual, persistence and one column per model, aligned by hour."""
    idx = block_indices(len(frame), rng)
    base_err = (frame["persistence"] - frame["actual"]).to_numpy()
    rows, boot = [], []
    for model in frame.columns.drop(["actual", "persistence"]):
        err = (frame[model] - frame["actual"]).to_numpy()
        stat, p, dbar = dm_test(err, base_err)
        diff = np.abs(err)[idx].mean(axis=1) - np.abs(base_err)[idx].mean(axis=1)
        lo, hi = ci(diff)
        rows.append({"period": period, "family": label, "model": model, "n_hours": len(frame),
                     "MAE_model": np.abs(err).mean(), "MAE_persistence": np.abs(base_err).mean(),
                     "MAE_difference": dbar, "diff_ci_low": lo, "diff_ci_high": hi,
                     "dm_statistic": stat, "p_value": p})
    for model in frame.columns.drop("actual"):
        err = np.abs((frame[model] - frame["actual"]).to_numpy())
        lo, hi = ci(err[idx].mean(axis=1))
        boot.append({"period": period, "model": model, "MAE": err.mean(), "ci_low": lo, "ci_high": hi,
                     "n_hours": len(frame)})
    return pd.DataFrame(rows), pd.DataFrame(boot)


def validation_frame():
    v = pd.read_csv(VALIDATION).pivot(index="target_timestamp", columns="model", values="pred_kwh")
    actual = pd.read_csv(VALIDATION).drop_duplicates("target_timestamp").set_index("target_timestamp")["actual_kwh"]
    sel = pd.read_csv(SELECTED).set_index("target_timestamp")
    if not np.allclose(sel["actual_kwh"].reindex(actual.index), actual):
        raise ValueError("Selected-model predictions are not aligned with the validation hours")
    names = {"DecisionTree": "Decision Tree (40 features)", "GradientBoosting": "Gradient Boosting (40)",
             "RandomForest": "Random Forest (40)", "Ridge": "Ridge (40)", "SVR": "SVR (40)",
             "Yesterday": "Yesterday baseline", "LastWeek": "Last-week baseline"}
    frame = v.rename(columns=names).rename(columns={"Persistence": "persistence"})
    frame.insert(0, "SVR (AB, selected)", sel["pred_kwh"].reindex(actual.index))
    frame.insert(0, "actual", actual)
    return frame.sort_index()


def final_frame():
    f = pd.read_csv(FINAL)
    return pd.DataFrame({"actual": f["actual_kwh"].to_numpy(), "persistence": f["baseline_pred_kwh"].to_numpy(),
                         "SVR (AB, selected)": f["pred_kwh"].to_numpy()}, index=f["target_hour"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    dm_v, boot_v = compare(validation_frame(), "development validation, 8 comparisons",
                           "development validation (retrospective)", rng)
    dm_v["p_holm"] = holm(dm_v["p_value"])
    dm_f, boot_f = compare(final_frame(), "final test, 1 comparison", "final test (reported once)", rng)
    dm_f["p_holm"] = dm_f["p_value"]  # family of one
    dm = pd.concat([dm_v, dm_f], ignore_index=True)
    dm["significant_holm_5pct"] = dm["p_holm"] < ALPHA
    dm["verdict"] = np.select(
        [dm["significant_holm_5pct"] & (dm["MAE_difference"] < 0), dm["significant_holm_5pct"]],
        ["better (significant)", "worse (significant)"], "no significant difference")
    dm.to_csv(OUT / "dm_tests.csv", index=False, lineterminator="\n")
    pd.concat([boot_v, boot_f], ignore_index=True).to_csv(OUT / "bootstrap_mae.csv", index=False,
                                                          lineterminator="\n")
    settings = {"loss": "absolute error", "baseline": "Persistence (validation-selected best baseline)",
                "hac_lag_hours": HAC_LAG, "small_sample_correction": "Harvey-Leybourne-Newbold",
                "multiple_testing": "Holm step-down within the development-validation family (8 tests)",
                "bootstrap": f"moving block, {BLOCK}-hour blocks, {RESAMPLES} resamples, seed {SEED}",
                "alpha": ALPHA, "computed_by": "Part 4 from Part 3 prediction files; no refitting",
                "sources": [str(VALIDATION), str(SELECTED), str(FINAL)]}
    (OUT / "settings.json").write_text(json.dumps(settings, indent=2), newline="\n")
    print(dm[["period", "model", "MAE_model", "MAE_persistence", "diff_ci_low", "diff_ci_high",
              "dm_statistic", "p_value", "p_holm", "verdict"]].round(4).to_string())


if __name__ == "__main__":
    main()
