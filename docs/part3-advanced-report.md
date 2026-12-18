# SmartWatt | Part 3 advanced evaluation
EC5203 • Group 19 EnergyScope • Dileepa Nayanajith

## Headline
The earlier locked SVR (17 inputs, C=1, epsilon=0.01, gamma=scale) remains the deployed model. The new evaluation compared 10 regression algorithms plus 3 naive baselines and examined the locked SVR separately. It used only the 2,497 development records. All findings below are **retrospective exploratory development findings** (not new independent test scores). The historical final test of 624 hours has not been rerun or used for model selection.

## Experimental design
- Source: [Part 3 branch, commit 19c4f02](https://github.com/DileepaNayanajith/SmartWatt-ML-Forecasting/tree/19c4f02d7c8217aa7cb045493bc76ecf18936561), first 2,497 data rows from hourly_features.csv. Source CSV labels represent upstream file-clock convention; timezone semantics inherited, not independently verified.
- Expanding outer training sizes 625, 1,249, 1,873; each validation window 624 hours; 1,872 distinct paired targets. No shuffled folds. Each outer validation window is excluded from its own fit and inner tuning.
- Ten candidate regressors use the same 17 features (energy history and calendar); nine use inner 3-split chronological grid search for MAE; Linear Regression has no tuned parameters. Five algorithms are added as **Part 3 exploratory comparators**, not changes to Part 2: Linear Regression, Lasso, KNN, Extra Trees, Histogram Gradient Boosting. All use training-only median imputation and scaling.
- Fixed historical SVR and its four feature-group variants are separate from the nested candidate comparison. The entire development set already informed earlier model/feature choices; no unbiased new test claim. Timing includes inner search and final outer refit, and prediction time is per 624 rows, hardware-dependent. No claim of causality or universal applicability.
- Original Part 3 checked-in final findings remain unchanged: SVR MAE 0.153341 kWh, RMSE 0.299045 kWh, R² 0.447905, 18.52% MAE improvement over Persistence on the historical 624-hour holdout. Source: [original report](https://github.com/DileepaNayanajith/SmartWatt-ML-Forecasting/blob/part-3-evaluation/docs/part3-results.md).

## 1. Nested model comparison

| Method | MAE kWh | Fold SD | RMSE kWh | Mean R² | Train MAE | Fit/search s | Infer s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SVR | 0.1974 | 0.0096 | 0.3913 | 0.3331 | 0.1991 | 0.7041 | 0.0213 |
| RandomForest | 0.2000 | 0.0068 | 0.3550 | 0.4525 | 0.1924 | 2.6202 | 0.0061 |
| HistGradientBoosting | 0.2024 | 0.0120 | 0.3598 | 0.4348 | 0.1572 | 0.5967 | 0.0039 |
| GradientBoosting | 0.2030 | 0.0121 | 0.3584 | 0.4416 | 0.1539 | 1.7961 | 0.0020 |
| ExtraTrees | 0.2055 | 0.0063 | 0.3597 | 0.4364 | 0.2125 | 1.1594 | 0.0052 |
| KNN | 0.2063 | 0.0087 | 0.3678 | 0.4116 | 0.2236 | 0.0631 | 0.0074 |
| Lasso | 0.2122 | 0.0075 | 0.3656 | 0.4181 | 0.2311 | 0.0447 | 0.0018 |
| Ridge | 0.2162 | 0.0066 | 0.3671 | 0.4134 | 0.2308 | 0.0458 | 0.0010 |
| LinearRegression | 0.2169 | 0.0064 | 0.3676 | 0.4118 | 0.2311 | 0.0069 | 0.0012 |
| DecisionTree | 0.2195 | 0.0138 | 0.3883 | 0.3430 | 0.2020 | 0.0788 | 0.0010 |
| Persistence | 0.2336 | 0.0050 | 0.4384 | 0.1604 | — | — | — |
| LastWeek | 0.3011 | 0.0377 | 0.5486 | -0.3048 | — | — | — |
| Yesterday | 0.3146 | 0.0228 | 0.5740 | -0.4317 | — | — | — |

The nested SVR has the lowest candidate MAE (0.197394), whereas Random Forest achieves lower RMSE and higher R². The separately fixed previously locked SVR has MAE 0.192691, close to the original report's 0.192688. Different sklearn versions prevent exact reproduction. This is not an unbiased comparison of the locked model vs nested candidates because its settings were selected on historical development data. Use MAE as primary selection criterion; large errors remain important.

Figure: model_comparison.png. Error bars are fold SD, not confidence intervals.

## 2. Hypothesis testing
H0: mean paired absolute-loss difference equals zero. H1: it differs from zero. Define difference = absolute error of competitor minus absolute error of locked SVR AB. Positive values favor SVR. Two-sided asymptotic Diebold–Mariano with Bartlett/Newey–West HAC lag 24, sensitivity lag 48; Holm adjusted p-values within the seven planned contrasts and alpha 0.05. Paired fold-stratified circular block bootstrap (4,000 draws, 24h blocks; 48h sensitivity) gives marginal, not simultaneous, percentile 95% confidence intervals. Fold boundaries remain contiguous for HAC; changing training size may alter error distributions. The bootstrap conditions on the observed folds and does not capture model refitting uncertainty.

| Comparator | Δ MAE kWh | CI low | CI high | Raw p | Holm p | Holm p (HAC48) |
| --- | --- | --- | --- | --- | --- | --- |
| Persistence | 0.0409 | 0.0312 | 0.0509 | 1.4e-16 | 8.4e-16 | 2.28e-14 |
| Yesterday | 0.1219 | 0.0985 | 0.1469 | 3.92e-22 | 2.74e-21 | 8.42e-18 |
| LastWeek | 0.1084 | 0.0830 | 0.1355 | 1.36e-14 | 6.78e-14 | 1.88e-12 |
| RandomForest | 0.0073 | 0.0015 | 0.0132 | 0.015 | 0.015 | 0.00989 |
| LockedSVR_A | 0.0069 | 0.0029 | 0.0109 | 0.00119 | 0.00238 | 0.00471 |
| LockedSVR_ABC | 0.0434 | 0.0326 | 0.0550 | 3.08e-12 | 1.23e-11 | 1.13e-08 |
| LockedSVR_ABCD | 0.0425 | 0.0315 | 0.0539 | 5.44e-12 | 1.63e-11 | 1.46e-08 |

All seven contrasts meet the nominal Holm-adjusted 0.05 threshold in the retrospective development sample, including the 48-hour lag sensitivity. The inference is exploratory because reference settings and comparisons were informed by previous development results, with changing fold fits and one household. Do not claim a new confirmatory proof or that performance necessarily generalizes. The persistence contrast has a 0.040899 kWh average MAE gain (17.51%) and 24-hour block interval about [0.0312, 0.0509] kWh. The Random Forest comparison is smaller and should be interpreted cautiously. CI values are not adjusted for multiple comparisons. A future independent chronological external dataset is necessary to confirm the hypotheses.

Figure: hypotheses.png.
Methods reference: Diebold, F.X. and Mariano, R.S. (1995), Comparing Predictive Accuracy, Journal of Business & Economic Statistics, 13(3), 253–263, [paper](https://users.ssc.wisc.edu/~behansen/718/DieboldMariano1995.pdf). Holm (1979), A Simple Sequentially Rejective Multiple Test Procedure, Scandinavian Journal of Statistics, 6(2), 65–70.

## 3. Feature ablation (locked SVR)
| Set | Features | MAE kWh | RMSE kWh | Mean R² |
| --- | --- | --- | --- | --- |
| A | 14 | 0.1996 | 0.3846 | 0.3567 |
| AB | 17 | 0.1927 | 0.3719 | 0.3980 |
| ABC | 38 | 0.2361 | 0.4017 | 0.2952 |
| ABCD | 40 | 0.2352 | 0.3986 | 0.3059 |

A = history, B = calendar, C = temperature/humidity, D = lighting. AB is lowest MAE among these tested groups; adding C/D hurts performance under transferred SVR settings. This is conditional on the fixed estimator; not evidence that temperature is never useful. Figure: ablation.png.

## 4. Learning curves
| Model | Train fraction | Mean rows | Train MAE | Validation MAE |
| --- | --- | --- | --- | --- |
| RandomForest | 25% | 312 | 0.0922 | 0.2229 |
| RandomForest | 50% | 624 | 0.1049 | 0.2147 |
| RandomForest | 75% | 936 | 0.1121 | 0.2058 |
| RandomForest | 100% | 1249 | 0.1259 | 0.1998 |
| SVR | 25% | 312 | 0.1075 | 0.2147 |
| SVR | 50% | 624 | 0.1266 | 0.2049 |
| SVR | 75% | 936 | 0.1335 | 0.1974 |
| SVR | 100% | 1249 | 0.1459 | 0.1927 |

For fixed SVR and fixed RF, validation MAE decreases as more recent training history is added. The train/validation gap persists but narrows. Since each fraction is the most recent chronological suffix, changes in season coverage also matter; this is not a randomized sample-size experiment. RF here uses fixed depth 8, not the nested RF from Section 1. Figure: learning_curves.png.

## 5. Hyperparameter sensitivity (SVR AB)
| C | epsilon | MAE kWh | RMSE kWh | Mean R² |
| --- | --- | --- | --- | --- |
| 0.1 | 0.01 | 0.1961 | 0.3923 | 0.3301 |
| 0.1 | 0.05 | 0.1970 | 0.3906 | 0.3360 |
| 0.1 | 0.1 | 0.1981 | 0.3874 | 0.3471 |
| 1.0 | 0.01 | 0.1927 | 0.3719 | 0.3980 |
| 1.0 | 0.05 | 0.1932 | 0.3692 | 0.4072 |
| 1.0 | 0.1 | 0.1976 | 0.3663 | 0.4165 |
| 10.0 | 0.01 | 0.2201 | 0.3974 | 0.3154 |
| 10.0 | 0.05 | 0.2188 | 0.3922 | 0.3331 |
| 10.0 | 0.1 | 0.2269 | 0.3910 | 0.3370 |

C=1, epsilon=0.01 has the lowest observed MAE in this small grid. This confirms consistency with the historic setting on reused development data, not a new confirmatory test. No settings are changed. Figure: sensitivity.png.

## 6. Residual analysis
Residual = actual minus predicted. Mean residual = 0.06537 kWh (positive means underprediction); residual SD = 0.36680 kWh; ACF at 1h = 0.121, at 24h = 0.072. The residual distribution is asymmetric; scatter and time plot show missed peaks and some temporal dependence. The old report's test-peak caveat remains important. Figure: residuals.png.

## 7. Reproduction and test status
Environment: Python 3.12.16, sklearn 1.8.0, pandas 2.2.3, NumPy 2.3.5, SciPy 1.17.0. Five independent add-on software checks passed via direct calls (pytest unavailable locally). Actual experiment completed all three folds. The original repository's 29 tests were not rerun because git/archive transfer failed; checked-in source documentation reports them. Fresh model binaries, deployment change, upstream editing, commits, merges and pushes are not part of this delivery. The source CSV was retrieved through GitHub's rendered file view and only development records were saved. Source canonicalized-data fingerprint is in provenance.json.

### 7a. Repository integration check (2026-12-18)
The statements above describe the original offline run. After the files were added to `part-3-evaluation` (base commit 19c4f02), the following was measured in the repository's own environment (Python 3.9.6, scikit-learn 1.6.1, pandas 2.2.3, NumPy 2.0.2, SciPy 1.13.1, matplotlib 3.9.4):
- `python -m pytest -q`: 34 passed (the 29 existing tests plus the 5 in `tests/test_part3_advanced.py`).
- Independent rerun `python -m src.part3_advanced --out <new folder>` (kept outside the repository; the committed `results/part3_advanced/` files are the original run, unchanged): identical nested parameters for every model and fold; every model's mean MAE within 0.00006 kWh of `model_comparison.csv`; locked SVR AB MAE 0.192688 kWh, matching the original Part 3 report exactly; all seven Holm-adjusted contrasts rejected again at 0.05; ablation, sensitivity and residual summaries within 0.0001 kWh, learning-curve values within 0.001 kWh.
- Target values and Persistence/Yesterday/LastWeek forecasts in `predictions.csv` equal the repository's `hourly_features.csv` exactly. The `dev_canonical_csv_sha256` recorded in `provenance.json` differs from the value obtained from the repository file (`3a67b4fd…`); this is attributed to the CSV having been obtained via GitHub's rendered view (different serialisation), since the data values agree.
- The final 624-hour holdout (rows 2,498–3,121, from 2016-05-01 18:00 file clock) was not read, and no file under `results/part3/` was modified. These remain exploratory development results, not confirmatory evidence.

See docs/part3-advanced-run.md and presentation-ready.md. The prediction CSV, fold metrics, tuned parameter records and all figures are in results/part3_advanced/.
