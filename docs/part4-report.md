# Part 4: Dashboard, statistical comparison and deployment

SmartWatt · EC5203 · Group 19 EnergyScope

Every number on the dashboard and in this document is read from a result file or computed from
Part 3's saved predictions. The locked model is unchanged (`models/smartwatt_final.joblib`, estimator
hash `1fa86a904e53…`), the final-test split is unchanged, and nothing was refitted or retuned.

## 1. What changed in this upgrade

| File | Change |
| --- | --- |
| `dashboard/app.py` | Rebuilt into six sections: Overview, Energy forecasting, Model comparison, Statistical analysis, Model optimization, System information |
| `dashboard/results.py` | New: reads Part 3 result files; returns nothing (and the page says so) if a file is missing |
| `dashboard/replay.py` | Added `validate_inputs` for the hand-edited forecast |
| `src/part4_stats.py` | New: Diebold–Mariano tests, Holm correction, 95 % block-bootstrap intervals, from Part 3's prediction files |
| `results/part4/` | Output of `part4_stats`: `dm_tests.csv`, `bootstrap_mae.csv`, `settings.json` |
| `tests/test_part4.py` | New: 6 tests (input validation, Holm by hand, DM direction, saved stats match Part 3 predictions, only measured models shown) |
| `.streamlit/config.toml` | Teal/white theme |
| `docs/part4-screenshots/` | 11 screenshots of the tested app |

**Scope note.** The brief asked for 10 algorithms. Part 3 on GitHub compares **5 algorithms
(Ridge, Decision Tree, Random Forest, Gradient Boosting, SVR) and 3 baselines (Persistence,
Yesterday, Last week)**. The dashboard shows exactly those and says so on the page. A 10-algorithm
comparison would need new Part 2/3 runs by the team; nothing was invented to fill the gap.

**Labelling.** Each section carries a badge:
blue = development validation (used to choose the model, so optimistic),
orange = Part 3's one-time final test,
green = computed live by the locked model,
purple = statistics computed in Part 4 from Part 3 prediction files.

## 2. Key results

### Final test (624 unseen hours, 1–27 May 2016, scored once by Part 3)

| | SVR (A+B, 17 features) | Persistence |
| --- | --- | --- |
| MAE (kWh) | **0.1533** | 0.1882 |
| RMSE (kWh) | **0.2990** | 0.3517 |
| R² | **0.448** | 0.237 |
| MAE improvement | **18.52 %** | |

The dashboard replays the locked model on the same 624 hours and gets the same MAE, RMSE and R²
(test `test_replay_matches_part3_final_predictions`).

### Development validation (3 expanding folds, 1,872 hours, Part 2 settings, 40 features)

| Model | MAE | RMSE | R² | MAE vs Persistence |
| --- | --- | --- | --- | --- |
| Random Forest | 0.2184 | 0.3618 | 0.428 | +6.50 % |
| Ridge | 0.2319 | 0.3726 | 0.393 | +0.72 % |
| Persistence (baseline) | 0.2336 | 0.4384 | 0.160 | 0 |
| SVR | 0.2352 | 0.3986 | 0.306 | −0.71 % |
| Decision Tree | 0.2374 | 0.4302 | 0.178 | −1.65 % |
| Gradient Boosting | 0.2692 | 0.4049 | 0.270 | −15.26 % |
| Last week (baseline) | 0.3011 | 0.5486 | −0.305 | −28.89 % |
| Yesterday (baseline) | 0.3146 | 0.5740 | −0.432 | −34.69 % |

Feature ablation (validation MAE): every algorithm is best on **A+B (17 features)**; SVR on A+B
is lowest overall at **0.1927**.

| Model | A (14) | A+B (17) | A+B+C (38) | A+B+C+D (40) |
| --- | --- | --- | --- | --- |
| SVR | 0.1996 | **0.1927** | 0.2361 | 0.2352 |
| Gradient Boosting | 0.2170 | 0.1988 | 0.2578 | 0.2687 |
| Random Forest | 0.2112 | 0.1988 | 0.2188 | 0.2183 |
| Ridge | 0.2173 | 0.2162 | 0.2308 | 0.2319 |
| Decision Tree | 0.2278 | 0.2165 | 0.2353 | 0.2374 |

Trade-off: on A+B, Random Forest has a lower RMSE (0.3501) and higher R² (0.467) than SVR
(0.3719, 0.398), but SVR has the lower MAE, the declared selection rule.

## 3. Statistical analysis (computed in Part 4)

Method (`results/part4/settings.json`):
- **Diebold–Mariano** on absolute-error loss against Persistence, two-sided, Newey–West variance
  with 24 lags, Harvey–Leybourne–Newbold small-sample correction.
- **Holm** step-down correction across the 8 development-validation comparisons.
- **Moving-block bootstrap**, 24-hour blocks, 2,000 resamples, seed 42, 95 % percentile intervals.

| Comparison with Persistence | MAE difference | 95 % CI | DM | p | p (Holm) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| SVR A+B (selected), validation | −0.0409 | [−0.0511, −0.0313] | −8.26 | <0.0001 | <0.0001 | better |
| Random Forest (40), validation | −0.0152 | [−0.0276, −0.0014] | −2.27 | 0.0233 | 0.0932 | not significant |
| Ridge (40), validation | −0.0017 | [−0.0163, +0.0137] | −0.22 | 0.8252 | 1.0000 | not significant |
| SVR (40), validation | +0.0017 | [−0.0138, +0.0185] | 0.20 | 0.8391 | 1.0000 | not significant |
| Decision Tree (40), validation | +0.0039 | [−0.0135, +0.0217] | 0.45 | 0.6563 | 1.0000 | not significant |
| Gradient Boosting (40), validation | +0.0356 | [+0.0136, +0.0605] | 2.97 | 0.0030 | 0.0152 | worse |
| Last-week baseline, validation | +0.0675 | [+0.0379, +0.1008] | 4.20 | <0.0001 | 0.0002 | worse |
| Yesterday baseline, validation | +0.0810 | [+0.0552, +0.1064] | 6.19 | <0.0001 | <0.0001 | worse |
| **SVR A+B (selected), final test** | **−0.0349** | **[−0.0481, −0.0205]** | **−4.80** | **<0.0001** | n/a (one test) | **better** |

How to read it:
- The selected SVR beats Persistence on the unseen final test, and the 95 % interval of the
  difference stays below zero.
- Random Forest's raw p = 0.023 looks significant, but after Holm (8 tests) it is 0.093: not significant.
  This is exactly what the correction is for.
- The per-model MAE intervals overlap (final test: SVR 0.1533 [0.1185, 0.1890], Persistence 0.1882
  [0.1528, 0.2224]), yet the paired difference is significant. Both models face the same hard hours,
  so comparing hour by hour removes that shared noise.
- The validation p-value for the selected SVR is optimistic, because the same folds chose it.
  The final-test test is the independent evidence.

## 4. Optimization evidence shown

- **Learning curve**: validation MAE per expanding fold (625 → 1,249 → 1,873 training hours). The
  validation window also moves, so it is a fold-by-fold view, not a controlled learning curve.
- **Feature importance** (permutation, selected SVR, mean of 3 folds): y_lag_1h 0.0261 kWh,
  y_lag_2h 0.0233, y_roll_mean_3h 0.0217, hour_cos 0.0193, y_roll_mean_6h 0.0183.
- **Hyperparameters** (Part 2 grid, 40 features): best SVR C=1, epsilon=0.01 (0.2352); Random Forest
  max_depth=10, min_samples_leaf=5 (0.2184); Ridge alpha=10 (0.2319).
- **Peak hours** (final test, actual ≥ 1.22 kWh, 52 hours): SVR MAE 0.746 vs Persistence 0.704; SVR
  underpredicts by 0.716 kWh on average. The model's main weakness.
- **Robustness** (validation): SVR MAE 0.1927 normal, 0.1989 with 10 % missing energy history,
  0.2271 with energy history one hour late (+17.8 %).

## 5. How to run

```bash
py -3.10 -m venv --clear .venv
.venv\Scripts\python -m pip install -r requirements-dashboard.txt
python -m src.part3 refit --run results/part3 --model-output models/smartwatt_final.joblib
python -m src.part4_stats
python -m pytest -q
streamlit run dashboard/app.py
```

`part4_stats` only reads Part 3 prediction files; it never refits and never runs the final test.

---

## Demo script (about 6 minutes)

1. **Overview (45 s).** "SmartWatt predicts next-hour appliance energy for one house. 19,735
   ten-minute readings become 3,121 usable hours: 2,497 for development, 624 kept for one final test.
   The locked model is an SVR on 17 features. On the final test it reached MAE 0.153 kWh, 18.5 % better
   than Persistence. The colour badges tell you where every number comes from."
2. **Energy forecasting → Next-hour forecast (60 s).** Pick 2016-05-01 18:00. "Forecast 1.183, actual
   1.630, Persistence 1.820. Every input is from hours that already finished." Change `is_weekend` to 5:
   "The app validates inputs and refuses to forecast." Set it back.
3. **Actual vs predicted (45 s).** "Computed live from the locked model; the metrics match Part 3's
   recorded final test exactly." Zoom into a peak: "It follows the routine but stays under the tallest
   peaks."
4. **Model comparison (60 s).** "Part 3 compared 5 algorithms and 3 baselines. Sort the table. The
   heatmap shows every algorithm is best on 17 features; SVR on A+B is lowest. Random Forest has better
   RMSE, SVR better MAE, which was our rule."
5. **Statistical analysis (75 s).** "Is the gain real? Diebold–Mariano compares errors hour by hour.
   Random Forest looks significant at p = 0.023, but Holm correction for 8 tests makes it 0.093, so we do
   not claim it. On the final test the SVR is significantly better: difference −0.035 kWh, 95 % CI
   −0.048 to −0.021."
6. **Model optimization (45 s).** Show importance (last hour matters most), then Residuals & peaks:
   "On 52 peak hours the SVR is slightly worse than Persistence: our main limitation."
7. **System information (30 s).** Architecture, limitations, and how to reproduce.

## Presentation slides (maps onto the dashboard slides of the group deck)

1. **Dashboard purpose**: historical replay, not live; 6 sections; badge legend. *(01_overview)*
2. **Final model and headline result**: SVR A+B; final test MAE 0.1533 vs 0.1882, 18.52 %. *(01_overview)*
3. **Live forecast and input validation**: 1.183 vs 1.630; invalid input blocked. *(02, 02b)*
4. **Model comparison**: 5 algorithms + 3 baselines; ablation heatmap; trade-offs. *(03)*
5. **Is it significant?**: DM + Holm + bootstrap table; RF 0.023 → 0.093. *(04)*
6. **Final-test significance**: −0.0349 kWh, CI [−0.048, −0.021], p < 0.0001. *(05)*
7. **What the model relies on**: permutation importance. *(06)*
8. **Where it fails**: peak hours; residual plots; hourly error. *(07)*
9. **Robustness and limits**: delay +17.8 %, one house, not nested. *(08, 09)*

## Viva questions and answers

- **Why does the dashboard show 5 algorithms, not 10?** Part 3 measured 5. Showing 10 would mean
  inventing numbers. Adding more needs new Part 2/3 runs by the team.
- **Which numbers are honest estimates?** The orange final-test numbers: the model was locked before
  they were computed, and they were computed once. Blue validation numbers helped choose the model.
- **Did Part 4 change the model?** No. It loads the locked pipeline and checks its hash; the replay
  reproduces Part 3's final predictions exactly (a test checks this).
- **What is the Diebold–Mariano test?** It tests whether the average hour-by-hour difference in
  absolute error between two forecasts is zero, with a variance that allows neighbouring hours to be
  correlated.
- **Why Holm?** With 8 comparisons, about one in three could look significant by chance at 5 % each.
  Holm keeps the chance of any false positive at 5 %.
- **Why a block bootstrap?** Hourly errors are correlated within a day; resampling whole 24-hour
  blocks keeps that structure, so the intervals are not too narrow.
- **The MAE intervals overlap; how can the difference be significant?** The test is paired: both
  models are scored on the same hours, so the shared difficulty cancels out.
- **Why is SVR (40) not significant but SVR (17) is?** Fewer, cleaner features: the environment
  sensors added noise. That is what the ablation shows (0.2352 → 0.1927).
- **What is the main weakness?** Peaks: on the 52 final-test hours above 1.22 kWh, SVR MAE is 0.746
  against Persistence's 0.704.
- **What would a live version need?** A meter feed that arrives on time: a one-hour delay raised
  validation MAE by 17.8 %.
