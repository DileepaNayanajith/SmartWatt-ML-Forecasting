# Part 3 — Model Evaluation, Comparison and Optimization

EC5203 · Group 19 EnergyScope · SmartWatt

Part 3 uses the real Part 1 dataset and Part 2 predictions. Source teammate files
and commits are preserved. Measured tables and plots are in `results/part3/`;
see `docs/part3-results.md` for findings and limitations once the run is complete.
Synthetic fixtures in `tests/` are software checks, never measured findings.

## Setup

Use Python 3.11 from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-part3-tested.txt
python -m pytest -q
```

The complete environment is pinned. `requirements-part3.txt` lists only the
primary dependencies; `results/part3/environment.txt` records the run environment.
Some Matplotlib/pyparsing deprecation warnings are expected in this environment.

## Data and source handoff

- Part 1: `ea7cd0b`, `part1_output/data/processed/hourly_features.csv`, feature
  groups, `FEATURES.md` and the data-quality audit.
- Part 2: `ea0c217`, five model factories, selected parameters, training-time
  records, ML/baseline predictions and grid-search results in `results/`.
- Part 3 adapts `target_hour` → `target_timestamp`, `predicted_kwh` → `pred_kwh`,
  spaced ML names and lowercase baseline names without modifying source exports.
- The original split is reproduced exactly: 3121 hourly rows, first 2497 for
  development, last 624 for final test; three expanding-window validation folds
  of 624 rows each. Every algorithm and baseline must have identical target rows.
- Exported row IDs, target timestamps, actual values, three baseline lag values
  and reported validation metrics are checked against development data.

The upstream file clock has no timezone annotation. We explicitly inherit
Part 1's **fixed UTC+01:00 convention**, then use Europe/Brussels local calendar
for hourly/weekday diagnostics. The DST correction matches Part 1's calendar
features. Source timezone and start/end meaning of ten-minute intervals remain
upstream uncertainties, not externally verified facts. Chronological indexing
alone cannot prove preprocessing availability or source-unit correctness.

The 40 primary features are energy history (A, 14), calendar (B, 3), completed-hour
local temperature/humidity (C, 21) and lighting (D, 2). Random controls and
interpolated airport weather stay diagnostic-only. See Part 1 `FEATURES.md` for
names, units and availability at the start of target hour H.

## Commands in order

The checked-in run is evidence: do not overwrite or delete it to rerun final test.
For development reproduction use a fresh directory:

```bash
python -m src.part3 validation --run results/part3-reproduction
python -m src.part3 experiments --run results/part3-reproduction
```

`validation` reads only timestamp metadata and development values. It checks and
combines the eight Part 2 prediction series, computes metrics, and records input
SHA256 hashes, split details, package versions and provenance.

`experiments` performs 60 fresh fits: five tuned algorithms × four progressive
feature sets × three folds. A/AB/ABC/ABCD contain 14/17/38/40 features. Part 2's
selected hyperparameters are frozen while comparing feature sets; each pipeline
imputer/scaler is fitted only on that fold's training data. This is feature-set
optimization with transferred hyperparameters, not a new grid search per group.
All optimization candidates are measured in the same local environment.

It also audits local full-feature retraining against the original predictions.
Source package versions were not supplied, so exact reproduction is not assumed:
inspect `experiments/part2_reproduction_check.csv` and `reproduction_note.json`.
Original exported scores are retained separately from locally rerun results.

Selection is deterministic: lowest equal-fold mean validation MAE, then RMSE,
then feature count, then model name. Stability, high-consumption error, fit and
prediction times, importance and robustness are reported for interpretation.
Validation is reused after Part 2 hyperparameter tuning and Part 3 feature
selection: these are development scores, not unbiased nested-CV estimates.

## Lock and final test

The following steps were intended for the original untouched holdout. After the
committed final report exists, read it; **do not rerun the final evaluation**.

```bash
# Only for a genuinely new untouched holdout, after reviewing development results:
python -m src.part3 lock --run results/NEW_RUN
python -m src.part3 final --run results/NEW_RUN
```

`lock` freezes the algorithm, parameters, ordered features, baseline, training/test
boundary, schema, selection evidence and input hashes before test-target access.
The real run's lock is committed before the final-test evaluation commit.

`final` refits the full pipeline on all development rows, creates an exclusive
attempt directory, then loads the 624 holdout rows through a callback once. Both
the selected model and validation-selected baseline use the same held-out rows.
MAE/RMSE/R², baseline improvement, error groups, figures, pipeline and metadata
are saved. High-consumption thresholds use full-development targets only.
A failed attempt retains its marker. This prevents accidental local reruns;
it is not a global access-control system or proof of other teammates' behavior.

## Recreate the dashboard model without opening test targets

The fitted model binary is generated locally and ignored by Git. To reproduce
the locked model from a clone, fit on development only:

```bash
python -m src.part3 refit --run results/part3 --model-output models/smartwatt_final.joblib
```

This never evaluates or fits on holdout rows. It requires unchanged upstream
input hashes and identical estimator configuration, and refuses to overwrite an
existing artifact. A matching `.metadata.json` sidecar records the schema and
training boundary. Part 4 must pass the exact ordered features, units and timing
convention in that metadata. Do not retrain on the final-test period.

## Report definitions

- MAE and RMSE are in kWh. R² can be negative and is undefined for fewer than two
  targets or constant targets. Undefined CSV cells stay empty, never zero-filled.
- Equal-fold means and sample standard deviations are the primary comparison.
  Pooled metrics are separately labelled; R² across folds is not pooled R².
- Best baseline is selected using validation mean MAE. Improvement is
  `100 * (baseline_MAE - model_MAE) / baseline_MAE`; undefined at zero baseline MAE.
- High consumption: actual >= training 90th percentile in each validation fold.
  Final diagnostics use the full-development 90th percentile. Counts and signed
  bias reveal sparse events and underprediction.
- Hourly/weekday errors use the target hour's upstream local-calendar convention.
- Permutation importance: five repeats, seed 42, validation MAE increase, per fold.
  It measures reliance, not causation; correlated inputs and temporal disruption
  limit interpretation.
- Robustness: fixed fitted pipelines, seed 42, 10% missing rows (rounded up),
  one-hour exact-past feature delay; targets stay unchanged. Test energy outages
  on the selected model and temperature/humidity/multiple-sensor/delayed-local-
  environment scenarios on a 40-feature Random Forest reference. Sensor inputs
  absent from the selected feature set are explicitly inapplicable. Airport
  weather is not injected into the primary model to manufacture a delay test.

## Modules and checks

`src/evaluate.py` retains the generic prediction-file report interface.
`src/evaluation_experiments.py` accepts unfitted sklearn-compatible pipelines and
chronological feature frames. `src/evaluation_final.py` owns exclusive locks and
the final-attempt guard. `src/part3_handoff.py` adapts/checks the real handoff;
`src/part3.py` supplies the staged commands.

Tests cover known metrics, incomplete/mismatched/duplicate rows, chronology,
training-threshold leakage, source consistency, timezone assumptions, past-only
delays, repeated-fit isolation, deterministic importance, report generation,
locked-baseline scoring and one-attempt control flow. Real handoff tests inspect
development data only; final-stage tests use explicitly simulated temporary data.
