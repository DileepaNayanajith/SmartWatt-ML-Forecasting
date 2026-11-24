# Part 3 results — 24 November 2026

SmartWatt · EC5203 · Group 19 EnergyScope

## Outcome

The development-selected model is **SVR with energy history + calendar (AB,
17 features)**, RBF kernel, C=1.0, epsilon=0.01, gamma=scale. The saved pipeline
includes training-fitted median imputation and standard scaling. Persistence was
the best validation baseline. Selection was locked in commit `e1b1cbb` before
opening the final-test targets. No configuration changed after final evaluation.

On the 624-hour chronological final test, the locked model achieved:

| Method | MAE (kWh) | RMSE (kWh) | R² | Targets |
| --- | ---: | ---: | ---: | ---: |
| SVR, AB | 0.153341 | 0.299045 | 0.447905 | 624 |
| Locked Persistence baseline | 0.188205 | 0.351666 | 0.236515 | 624 |

MAE improvement over the validation-selected baseline: **18.52%**.
This is a historical next-hour replay using measurements available at each
forecast issue, including previously observed hours inside the test period.
It is not a 624-hour forecast made at the start of the holdout or live monitoring.

## Source and split

Real inputs are the checked-in Part 1 processed dataset (`ea7cd0b`) and Part 2
training code/predictions (`ea0c217`). Original teammate exports and commit
history are preserved. Dataset source/units/clock assumptions are inherited
from their audit; source data was not independently reprocessed from raw here.

3121 complete eligible hourly rows: first 2497 development, last 624 final test.
Three expanding folds have 625/1249/1873 training rows and 624 validation rows
each. ML and baseline row IDs, actual values and exact target timestamps agree.
The final period is 2016-05-01 17:00 through 2016-05-27 16:00 UTC under the
explicit upstream file-clock convention. It was scored through the guarded
loader only after the configuration lock was committed. Existing Part 2
schema/split tests read the complete CSV to verify row counts before that lock;
no held-out scores, target-based decisions or held-out training resulted from
those checks. Part 3 development commands load only development values and
holdout timestamp metadata.

All primary models use A/B/C/D features only; airport weather and random controls
are excluded. Read `part1_output/docs/FEATURES.md` and `results/part3/splits.json`.

## Validation and optimization

Original Part 2 full-feature results were independently recalculated from its
exported predictions. The best full-feature algorithm was Random Forest:
MAE 0.218412 kWh, versus Persistence 0.233590 kWh (6.50% improvement).

Part 3 then retrained all five algorithms on A/AB/ABC/ABCD (14/17/38/40 features)
using the same three folds: **60 fits and 20 candidate configurations**. Part 2
hyperparameters were kept fixed for each algorithm. This compares feature sets
with transferred parameters, not a fresh hyperparameter search per feature set.

The leading locally measured configurations were:

| Feature set | Model | Mean MAE (kWh) | Fold SD | Mean RMSE (kWh) | Mean R² |
| --- | --- | ---: | ---: | ---: | ---: |
| AB | SVR | 0.192688 | 0.010017 | 0.371912 | 0.398019 |
| AB | GradientBoosting | 0.198789 | 0.009825 | 0.352407 | 0.460096 |
| AB | RandomForest | 0.198816 | 0.006878 | 0.350066 | 0.466597 |
| A | SVR | 0.199573 | 0.009599 | 0.384611 | 0.356719 |
| A | RandomForest | 0.211153 | 0.006249 | 0.366382 | 0.416492 |

SVR AB validation MAE improves on Persistence by **17.51%**.
Mean MAE is the declared primary selection criterion. The AB Gradient Boosting
and Random Forest configurations have lower mean RMSE and higher R² than SVR
AB. The selected configuration therefore favors typical absolute error over the
best large-error performance. Fold SD and measured fit/prediction times are in
`experiments/ablation_summary.csv`; timing depends on this machine and workload.

Part 2 tuning and Part 3 feature selection reuse the same development folds;
validation results are selection evidence, not unbiased nested-CV estimates.
The held-out score was not used to switch models, features or parameters.

## Error analysis and feature reliance

Final overall signed bias is -0.055170 kWh. For the 52 final-test hours at or
above the training-only 90th-percentile threshold of **1.22 kWh**, selected-model
MAE is **0.746181 kWh** and signed bias is **-0.716151 kWh**. Strong
underprediction of consumption peaks is a material limitation, visible in the
scatter plot. Persistence has lower high-consumption MAE here (0.703846 kWh);
the overall MAE improvement does not extend to that subset. Do not describe this model as solving peak-demand forecasting.

Under the inherited local-calendar convention, hour 18 has the highest
selected-model final-test MAE (0.424702 kWh, 26 observations). Friday and Saturday
have higher errors than other weekdays in this holdout (0.223888 and 0.221372
kWh, 91 and 72 observations). These are descriptive findings for one period,
not universal household behavior. Full groups and counts are in
`final/error_analysis.csv`; validation hourly/weekday/high-consumption tables
are separately available for the original and optimized comparison.

Across validation folds, the strongest mean permutation MAE increases were
`y_lag_1h` (0.026064), `y_lag_2h` (0.023274), `y_roll_mean_3h` (0.021692),
`hour_cos` (0.019295) and `y_roll_mean_6h` (0.018311 kWh). Five repeats, seed 42.
Correlated historical features and disrupted temporal structure limit causal
interpretation; this measures fitted-model reliance.

## Robustness

Selected SVR AB validation MAE: normal 0.192688 kWh; 10% missing energy-history
rows with training-fitted imputation 0.198940; one-hour delayed energy history
0.227057. Missing rows are deterministically sampled with seed 42 (rounded up).
Targets do not change, and delayed inputs are retrieved only from exact earlier
observations, with training context for the first validation hour.

The selected model has no temperature/humidity or airport-weather inputs.
Temperature, humidity, multiple-sensor loss and delayed local-environment
scenarios were therefore additionally measured on the full-feature Random
Forest reference. Reference normal MAE was 0.218250 kWh and delayed local
inputs 0.218866. Missing-sensor variants had slightly lower observed MAE;
this does not establish that faults improve performance. All scenarios and fold
counts are recorded in `experiments/robustness_by_fold.csv`.

## Reproducibility limits

Part 2 did not supply its package versions or fitted binaries. Full-feature
Ridge and Decision Tree reproduce their exported fold MAEs to numerical
precision. Random Forest/SVR differ slightly, and Gradient Boosting has a
maximum absolute fold-MAE difference of 0.013468 kWh. The cause is unverified.
Original exports are kept intact; all 20 optimization candidates use the same
pinned local environment. Audit tables preserve both sets of measurements.

During Ridge fitting, NumPy/sklearn matrix routines emitted floating-point
warnings. All 60 fold scores were finite, and full-feature Ridge fold MAEs
matched the source within 1e-12. Warnings were not suppressed; details are in
`experiments/runtime_notes.json`. The selected SVR repeated-fit validation MAEs
matched its ablation scores within 1e-10.

Source timezone and ten-minute interval start/end semantics remain uncertain.
Part 1's fixed UTC+01:00 file-clock convention and Europe/Brussels local DST
calendar are explicit assumptions. The evaluation checks consistency and
chronology; it cannot certify upstream acquisition semantics or infer unseen
teammate experiments. Results describe one house and one holdout period.

## Artifacts, checks and handoff

`final/ATTEMPT.json` binds this final evaluation to the committed lock hash.
`final/final_test_predictions.csv`, metrics, baseline comparison, error groups,
plots, metadata and pipeline SHA256 are recorded alongside it. The real fitted
pipeline binary is generated locally and ignored by Git. The local dashboard
copy is `models/smartwatt_final.joblib` with its metadata sidecar.

The dashboard model can be reproduced from a clone without opening final-test
targets: `python -m src.part3 refit`. This refit was checked to be identical by
joblib object hash to the pipeline saved by the one-time final evaluation.
Reload, ordered 17-feature schema and prediction on development rows passed.
Part 4 must follow the metadata's feature names, units and availability rules.

29 tests passed on Python 3.11.17, covering simulated checks plus real
development-handoff checks. The final-stage tests use temporary simulated data,
never the real holdout. Plots were visually checked. See `docs/part3.md` for
setup, module interfaces, command order and the final-test reuse restriction.

Part 3 is complete for the supplied handoff. Part 4 dashboard integration and
the shared group report/presentation remain team tasks. Original teammate authorship and commit history remain intact.
