# Part 1: Data preparation, EDA and feature engineering

SmartWatt · EC5203 · Group 19 EnergyScope

Every number below is produced by `python -m src.part1_eda` and saved in `results/part1/`
(`summary.json`, `tables/`, `figures/`). Quality checks use all rows. Patterns and correlations
use the **development period only** (target hours up to 2016-05-01 17:00), so the final-test period was used for data integrity checks but not to select patterns, features or models.

## 1. What was done and what changed

| Item | Status |
| --- | --- |
| `src/preprocessing.py`, `src/features.py` | Were 4-line placeholders; now contain the code that rebuilds Part 1's tables from the raw UCI file |
| Committed outputs in `part1_output/` | **Unchanged.** Rebuilt tables are identical to them (max absolute difference 2.85e-14 or less, zero missing-value mismatches; `tables/reproduction_check.csv`) |
| `src/part1_eda.py` | New: EDA, 14 figures, 12 tables, 11 leakage/split checks |
| `tests/test_part1_features.py` | New: 7 tests (exact rebuild, leakage perturbation, split boundary, DST, hourly aggregation) |
| Final-test split | **Unchanged**: 2,497 development rows, 624 final-test rows |

Compatibility: the four Part 1 files that Part 3 fingerprints keep the exact SHA256 values recorded in
`results/part3/provenance.json` (hourly_features.csv `26f95277…`, feature_groups.json `9d967d11…`,
FEATURES.md `abb11dc8…`, data_quality_log.json `796fec9d…`). Any downstream evaluation that reads
`hourly_features.csv` and `feature_groups.json` (Part 3 compares 5 algorithms and 3 baselines on
part-3-evaluation) is unaffected, whatever number of algorithms it compares.

## 2. Raw data audit (all rows)

| Check | Result |
| --- | --- |
| Rows × columns | 19,735 × 29 |
| Time range | 2016-01-11 17:00 → 2016-05-27 18:00, every 10 minutes |
| Missing values | 0 |
| Duplicate timestamps / duplicate rows | 0 / 0 |
| Steps that are not 10 minutes | 0 |
| Appliances (Wh per 10 min) | mean 97.7, std 102.5, min 10, max 1,080, skew 3.39; all multiples of 10; none negative |
| Appliances outliers | 2,138 readings outside the IQR fences, 540 beyond 3 std. **Kept**: they are real appliance use, the peaks the forecast must handle |
| Random columns rv1, rv2 | correlation with hourly energy −0.0195 (development); identical to each other |

Source: `tables/raw_column_stats.csv` (mean, std, quartiles, skew, IQR and z-score outlier counts for every column).

## 3. From 10-minute readings to hours

- `y_kwh` = sum of the six Appliances readings in a clock hour ÷ 1000 (Wh → kWh).
- `lights_wh` = sum of the six lights readings; temperatures, humidities and weather = hourly mean.
- An hour with fewer than six readings becomes NaN and is **never imputed**.
- Result: 3,290 hours, 3,289 complete (only 2016-05-27 18:00 has a single reading).
- ML-ready rows: **3,121** = 3,290 − 168 warm-up hours (lag 168 needs a full week) − 1 incomplete hour.

## 4. Target distribution (2,497 development rows)

| Statistic | kWh |
| --- | --- |
| mean / median | 0.585 / 0.37 |
| std | 0.496 |
| min / max | 0.17 / 3.65 |
| p10 / p25 / p75 | 0.25 / 0.30 / 0.65 |
| **p90** | **1.22** (Part 3's peak threshold) |
| p95 / p99 | 1.70 / 2.60 |
| skew | 2.40 |
| high IQR outliers | 271 hours |

Right-skewed: most hours are quiet (median 0.37 kWh); a few are very high. Figures 02 and 12.

## 5. Consumption patterns (development period, household local time)

**Hourly (figure 03, `tables/hourly_profile.csv`).** Night is flat (03:00 mean 0.285 kWh). Use rises
from 08:00 (0.599), stays high around midday (11:00 0.840) and peaks at **18:00 (1.254 kWh,
weekday 1.313, weekend 1.106)**. Weekends are higher late morning (11:00: 1.024 vs 0.765 on weekdays).

**Weekly (figure 04, `tables/weekday_profile.csv`).** Monday highest (0.705 kWh/hour), Thursday lowest
(0.538); Friday 0.611 and Saturday 0.623 are also above average. Figure 05 shows the 18:00 peak is
strongest Monday, Tuesday and Thursday.

**Daily (figure 06).** Median complete day 13.26 kWh. The lowest days are 27–29 January
(5.40–6.92 kWh) and 22 January (6.58): a visible quiet spell in figure 01, likely an absence. Kept
as real data; no rows removed.

**Daylight saving (figure 13).** Comparing the mean daily profile three weeks before and after
2016-03-27: correlation 0.832 with no shift, **0.943 when the after-profile is moved one hour
earlier on the file clock**, 0.568 when moved later. Routines appear an hour earlier on the file clock
after the DST date, so the file clock does not follow summer time. Calendar features therefore use
local time = file clock + 1 h from 2016-03-27 02:00. (Assumption about the source clock, not
confirmed with the data publisher.)

## 6. Correlation analysis (development period)

**Autocorrelation of hourly energy (figure 07, `tables/autocorrelation.csv`):**

| Lag (h) | 1 | 2 | 3 | 6 | 12 | 24 | 168 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r | 0.575 | 0.462 | 0.299 | 0.040 | −0.170 | 0.298 | 0.328 |

Strong short memory (1–3 h), a daily cycle (peaks every 24 h) and a weekly echo (168 h): this is
why those lags are features. Lag 12 is negative (opposite half of the day).

**Same-hour sensors vs energy (figure 08):** lights 0.281, T2 0.201, RH_out −0.199, T3 0.169,
T6 0.165. These are weak, and they are **same-hour** values that would not be known at forecast
time, so they only motivate the lagged versions.

**40 features vs target (figures 09, 10; `tables/feature_target_correlation.csv`):** top Pearson
y_lag_1h 0.582, y_roll_mean_3h 0.547, y_roll_std_3h 0.480, y_lag_2h 0.477, y_roll_mean_6h 0.401;
hour_sin −0.334. Humidity lags are weak (|r| ≤ 0.12). No feature exceeds 0.95; this is a screening check, not proof of absence of leakage. The time-alignment and perturbation tests provide stronger evidence.

**Redundancy:** only two feature pairs reach |r| ≥ 0.9 (RH_3/RH_4 lags 0.905; 24 h rolling mean/std
0.904), but the temperature lags form a strongly correlated block (figure 09). Correlation is one
feature at a time; Part 3's ablation is the test of usefulness.

## 7. Feature engineering: formulas and purpose

Row = target hour H (index = start of H). y(H−k) = energy of the k-th completed hour before H.

| Group | Feature | Formula | Purpose |
| --- | --- | --- | --- |
| A | `y_lag_{1,2,3}h` | y(H−1), y(H−2), y(H−3) | Persistence: the last hours predict the next |
| A | `y_lag_6h`, `y_lag_12h` | y(H−6), y(H−12) | Same part / opposite part of the day |
| A | `y_lag_24h` | y(H−24) | Same hour yesterday (daily routine) |
| A | `y_lag_168h` | y(H−168) | Same hour last week (weekly routine) |
| A | `y_roll_mean_{3,6,24}h` | mean of y(H−1)…y(H−w) | Recent level, smoother than one lag |
| A | `y_roll_std_{3,6,24}h` | sample std (ddof 1) of y(H−1)…y(H−w) | Recent volatility (activity) |
| A | `y_change_1h` | y(H−1) − y(H−2) | Direction of the latest change |
| B | `hour_sin`, `hour_cos` | sin, cos(2π·local_hour(H)/24) | Time of day; 23:00 and 00:00 are neighbours |
| B | `is_weekend` | 1 if local day of H is Sat/Sun | Weekend routine; known in advance |
| C | `T{1..9}_lag_1h`, `RH_{1..9}_lag_1h` | hourly mean of the sensor during H−1 | Do conditions add information? (T6/RH_6 are outdoor) |
| C | `indoor_T_change_1h` | mean(T1–T9 without T6) at H−1 minus at H−2 | Heating / cooking activity |
| C | `indoor_RH_change_1h` | mean(RH_1–RH_9 without RH_6) at H−1 minus at H−2 | Showers, cooking |
| C | `T6_change_1h` | T6(H−1) − T6(H−2) | Outdoor trend |
| D | `lights_lag_1h_wh` | lights energy (Wh) during H−1 | Occupancy proxy (not a verified label) |
| D | `lights_change_1h_wh` | lights(H−1) − lights(H−2) | Change in activity |
| E (diagnostic) | `{T_out, Press_mm_hg, RH_out, Windspeed, Visibility, Tdewpoint}_lag_2h` | airport value of H−2 | Sensitivity test only |
| RV (diagnostic) | `rv1_lag_1h`, `rv2_lag_1h` | random value of H−1 | Negative control |

Primary set = A (14) + B (3) + C (21) + D (2) = **40 features**. Part 3 later selected A+B (17).

## 8. Data leakage: risks and how each is prevented

| Risk | Prevention | Evidence |
| --- | --- | --- |
| Using hour H's own values | Every feature is shifted ≥ 1 hour; rolling windows start at H−1 | Perturbation test: changing y, T1, RH_1 or lights at hour H leaves every feature of row H unchanged and changes row H+1 (`tables/leakage_checks.csv`, tests) |
| `shift(k)` meaning "k rows" instead of "k hours" | `build_features` refuses an index with gaps | Test `test_gap_in_hourly_index_is_rejected` |
| Interpolated airport weather leaking the next hour | Excluded from the primary set; diagnostic copy delayed 2 h | 100 % of hours have perfectly linear 10-minute airport values vs 13.8 % (T1), 4.0 % (RH_1), 2.2 % (T6) for real sensors (figure 14) |
| Random noise columns | rv1/rv2 never in groups A–D | Correlation −0.0195 |
| Imputing incomplete hours | Incomplete hour set to NaN, dropped | 1 hour dropped |
| Test data shaping choices | EDA patterns/correlations on development rows only | `summary.json` → `eda_period` |
| Scaling/imputation fitted on all data | Not done in Part 1; Parts 2–3 fit them inside each training fold | Part 2/3 pipelines |
| Target copied into features | Check | max |r| = 0.582 (y_lag_1h) |

## 9. Chronological split verification (`tables/split_summary.csv`, figure 01)

| Set | Rows | First target hour | Last target hour |
| --- | --- | --- | --- |
| Development | 2,497 | 2016-01-18 17:00 | 2016-05-01 17:00 |
| Final test | 624 | 2016-05-01 18:00 | 2016-05-27 17:00 |
| Fold 1 train / validation | 625 / 624 | 01-18 17:00 / 02-13 18:00 | 02-13 17:00 / 03-10 17:00 |
| Fold 2 train / validation | 1,249 / 624 | 01-18 17:00 / 03-10 18:00 | 03-10 17:00 / 04-05 17:00 |
| Fold 3 train / validation | 1,873 / 624 | 01-18 17:00 / 04-05 18:00 | 04-05 17:00 / 05-01 17:00 |

No shuffling, no overlap; every validation and test hour comes after its training hours. The test
starts at 2016-05-01 18:00 on the file clock = 17:00 UTC, exactly Part 3's recorded `test_start`.
Times here are the file clock; Part 3 reports UTC (one hour earlier).

## 10. Reproduce

```bash
# data/raw/energydata_complete.csv from the UCI page (SHA256 2820bf71…; git-ignored)
python -m src.part1_eda
python -m pytest tests/test_part1_features.py
```

## 11. Limitations

- One house, 4.5 months (January–May); no summer or autumn.
- Timestamp convention (start vs end of interval, time zone) is not documented by the source; the DST
  correction is inferred from the data (section 5).
- Lights are a proxy for occupancy, not a label.
- The quiet spell of 22–29 January is kept; it may be an absence the model cannot know about.
- Feature usefulness is decided in Part 3 (ablation), not by correlation here.

---

## Presentation slides (Part 1)

1. **The data.** 19,735 ten-minute readings, one Belgian house, 11 Jan – 27 May 2016. 0 missing,
   0 duplicates, 0 gaps. Target: next-hour appliance energy in kWh. *(figure 01)*
2. **From 10 minutes to hours.** Sum ÷ 1000 for energy, mean for sensors, incomplete hours never
   imputed → 3,290 hours → 3,121 usable rows (168 warm-up + 1 incomplete dropped).
3. **What the data looks like.** Right-skewed (median 0.37, p90 1.22, max 3.65 kWh). Peaks kept: they
   are real use. *(figures 02, 12)*
4. **Patterns.** Flat nights, 18:00 peak (1.25 kWh), weekend late mornings, Monday highest.
   *(figures 03, 05)*
5. **Why these lags.** Autocorrelation 0.575 at 1 h, peaks every 24 h, 0.328 at 168 h.
   *(figure 07)*
6. **40 features in four groups.** Energy history, calendar, indoor environment, lights; formulas
   in section 7.
7. **The leakage rule.** Only hours finished before H. Perturbation test, interpolated airport weather
   (100 % linear) excluded, DST correction (0.943 vs 0.832). *(figures 13, 14)*
8. **Checked and reproducible.** Rebuilt tables identical to the committed ones; 11/11 checks;
   7 tests; split unchanged (2,497 / 624).

## Viva questions and answers

- **Why sum energy but average temperature?** Energy accumulates over the hour (Wh add up);
  temperature is a level, so the mean describes the hour.
- **Why not fill the incomplete hour?** A filled value would be invented data used as a target.
  Only one hour is affected, so dropping it costs nothing.
- **Why did you keep the outliers?** The high values are real appliance use (oven, washing machine),
  and peaks are exactly what the forecast must handle. Removing them would make the model look better
  than it is.
- **Why lag 1, 24 and 168?** Autocorrelation is 0.575 at 1 h, 0.298 at 24 h and 0.328 at 168 h:
  short memory, daily and weekly routine (figure 07).
- **Why shift before rolling?** So the window covers H−1…H−w. Rolling without the shift would include
  hour H, the value we are predicting.
- **How do you prove there is no leakage?** We change one hour's energy or sensor value and rebuild:
  every feature of that hour stays the same; future hours can change according to the lag and rolling windows. That check
  runs in the tests.
- **Why exclude airport weather?** It was recorded hourly and filled in between: 100 % of its hours
  are perfectly straight lines, so the 10-minute values inside an hour already contain the next
  hourly reading. Real sensors are 2–14 % linear.
- **Why the DST correction?** After 27 March the household routine lines up one hour earlier on the
  file clock (0.943 vs 0.832), so the file clock stayed on winter time. Calendar features must use
  the time people actually lived by.
- **Why sin and cos for the hour?** A plain hour number puts 23 and 0 far apart; sin/cos puts them
  next to each other on a circle.
- **Why drop 168 rows?** Lag 168 needs a full previous week; earlier rows would have missing inputs.
- **Did correlation choose the features?** No. Correlation guided which lags and groups to build;
  Part 3's ablation decided which groups to keep (A+B).
- **Is the split chronological?** Yes: 2,497 development then 624 final-test hours, three expanding
  folds inside development, no shuffling, no overlap (figure 01).
- **What would you improve?** More houses and seasons, confirm the timestamp convention with the
  source, and a real occupancy signal.


## Independent handover verification (additional offline audit)

The committed processed files were retrieved from GitHub and verified without
the git-ignored raw UCI file. The original EDA results are preserved, not
claimed as a fresh raw-data run.

```bash
python -m src.part1_verify
python -m unittest discover -s tests -p test_part1_handover.py -v
# Optional: save the machine-readable result
python -m src.part1_verify --output results/part1/handover_verification.json
```

- Seven SHA256 fingerprints matched; all original Part 1 handover files are unchanged.
- All three feature tables rebuilt from the committed hourly table, with exact index
  and column alignment and absolute numeric tolerance 1e-9.
- The complete 40-feature formula set was checked independently at six development
  forecast origins (including DST and validation boundaries).
- Six full-suffix perturbation checks passed: changing all measured values at and
  after an origin did not change primary inputs at or before that origin.
- Nine offline unittest tests passed. Python 3.12, pandas 2.2.3, NumPy 2.3.5,
  scikit-learn 1.8.0. The older pytest suite was not rerun in this environment
  because pytest was unavailable.
- Repository integration check (2026-12-18; Python 3.9.6, pandas 2.2.3, NumPy 2.0.2,
  scikit-learn 1.6.1): `python -m src.part1_verify` passed and reproduced
  `handover_verification.json` byte-for-byte; `python -m pytest -q` gave 15 passed,
  1 skipped (the raw-UCI test in `test_part1_features.py`, raw file not present).
- Raw-to-hourly reproduction was not rerun because the raw file was absent;
  the verifier checks the original raw hash and rebuild automatically if it is supplied.

### Exploratory development-fold shift check

The following are descriptive summaries of the existing chronological folds
only (kWh per target hour), not model scores or hypothesis tests.

| Fold | Train mean | Validation mean | Train p90 | Validation p90 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.5812 | 0.5675 | 1.318 | 1.160 |
| 2 | 0.5743 | 0.6034 | 1.232 | 1.220 |
| 3 | 0.5840 | 0.5871 | 1.228 | 1.170 |

Variation in the mean and upper tail is a reason to retain expanding-window
validation rather than randomly shuffle. This does not establish statistical
significance. The final test was excluded from these summaries. Source:
[`handover_verification.json`](../results/part1/handover_verification.json).

Forecast-time assumption: each completed hour is available when the next hour
begins, with no sensor-publication delay. The time-zone and interval labelling
conventions remain inferred rather than confirmed by the data provider; actual
deployment would require checking them and sensor latency. The model evaluation
and hyperparameter selection remain Part 2/3 responsibilities.
