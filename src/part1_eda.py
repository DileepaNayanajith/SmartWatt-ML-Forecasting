"""Part 1 exploratory data analysis and feature verification.

Run from the repository root (needs data/raw/energydata_complete.csv):
    python -m src.part1_eda
Writes figures, tables and summary.json to results/part1/. Committed Part 1 outputs are read, never
modified. Quality checks use all rows; patterns and correlations use development hours only, so the
final-test period informs nothing here.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402

from src.features import (DST_START, ENERGY_LAGS, build_diagnostics, build_features,  # noqa: E402
                          local_clock, ml_ready)
from src.preprocessing import (AIRPORT_WEATHER, HUMIDITIES, RANDOM_COLUMNS,  # noqa: E402
                               TEMPERATURES, audit_raw, load_raw, to_hourly)

PROCESSED = Path("part1_output/data/processed")
OUT = Path("results/part1")
FIG, TAB = OUT / "figures", OUT / "tables"
# Split used by Parts 2-4 (src/train.py on part-2-training, results/part3/splits.json on part-3-evaluation)
DEV_ROWS, TEST_ROWS, N_FOLDS = 2497, 624, 3
PART3_TEST_START_UTC = pd.Timestamp("2016-05-01 17:00:00")  # file clock is fixed UTC+01:00
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)


def heatmap(ax, matrix, labels, title):
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(len(labels)), labels, fontsize=6)
    ax.set_title(title)
    return im


def read_committed(name):
    return pd.read_csv(PROCESSED / name, parse_dates=[0]).set_index(pd.read_csv(PROCESSED / name, nrows=0).columns[0])


def max_diff(a, b):
    nan_mismatch = int((a.isna() != b.isna()).sum().sum())
    return float(np.nanmax(np.abs(a.to_numpy(float) - b.to_numpy(float)))), nan_mismatch


def reproduction(hourly, features):
    rows = []
    mine = {"hourly_clean.csv": hourly, "hourly_features_all_rows.csv": features,
            "hourly_features.csv": ml_ready(features),
            "diagnostic_features.csv": build_diagnostics(hourly).loc[ml_ready(features).index]}
    for name, table in mine.items():
        ref = read_committed(name)
        same_shape = table.shape == ref.shape and list(table.columns) == list(ref.columns)
        diff, nan_mismatch = max_diff(table, ref) if same_shape else (np.inf, -1)
        rows.append({"file": name, "rows": len(ref), "columns": ref.shape[1], "same_columns": same_shape,
                     "max_abs_diff": diff, "nan_mismatches": nan_mismatch,
                     "identical": same_shape and diff <= 1e-9 and nan_mismatch == 0})
    return pd.DataFrame(rows)


def split_table(ml):
    dev, test = ml.iloc[:DEV_ROWS], ml.iloc[DEV_ROWS:]
    rows = [("development", dev), ("final test", test)]
    for fold, (tr, va) in enumerate(TimeSeriesSplit(n_splits=N_FOLDS).split(dev), start=1):
        rows += [(f"fold {fold} train", dev.iloc[tr]), (f"fold {fold} validation", dev.iloc[va])]
    table = pd.DataFrame([{"set": n, "rows": len(d), "first_target_hour": d.index.min(),
                           "last_target_hour": d.index.max()} for n, d in rows])
    return dev, test, table


def leakage_checks(hourly, features, ml, dev, test, groups):
    checks = []

    def add(name, passed, detail):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # Perturbation: changing hour H must not change any feature of row H, only later rows.
    i = len(hourly) // 2
    for col in ["y_kwh", "T1", "lights_wh"]:
        bumped = hourly.copy()
        bumped.iloc[i, bumped.columns.get_loc(col)] += 100
        new = build_features(bumped).drop(columns="y_kwh")
        old = features.drop(columns="y_kwh")
        same_row = np.allclose(new.iloc[i], old.iloc[i], equal_nan=True)
        later = not np.allclose(new.iloc[i + 1], old.iloc[i + 1], equal_nan=True)
        add(f"perturb {col} at hour H", same_row and later,
            f"row H unchanged={same_row}; row H+1 changed={later}")
    primary = [f for g in "ABCD" for f in groups[g]]
    add("target not among features", "y_kwh" not in primary, f"{len(primary)} primary features")
    banned = set(AIRPORT_WEATHER + RANDOM_COLUMNS)
    add("no current-hour or excluded columns in primary set",
        not [f for f in primary if f in banned or f in TEMPERATURES + HUMIDITIES],
        "only *_lag_*, *_roll_*, *_change_* and calendar columns")
    add("airport weather and rv1/rv2 kept out of groups A-D",
        not [f for f in primary if f.split("_lag")[0] in banned], "groups E and RV are diagnostic only")
    corr = ml.iloc[:DEV_ROWS][primary].corrwith(ml["y_kwh"].iloc[:DEV_ROWS]).abs()
    add("no feature suspiciously close to the target", corr.max() < 0.95,
        f"max |Pearson r| = {corr.max():.3f} ({corr.idxmax()})")
    add("split is chronological with no overlap", dev.index.max() < test.index.min(),
        f"development ends {dev.index.max()}, test starts {test.index.min()}")
    add("split sizes unchanged", (len(dev), len(test)) == (DEV_ROWS, TEST_ROWS), f"{len(dev)} / {len(test)}")
    add("test start matches Part 3 record", test.index.min() - pd.Timedelta(hours=1) == PART3_TEST_START_UTC,
        f"{test.index.min()} file clock = {PART3_TEST_START_UTC} UTC")
    add("every ML-ready row has a full week of history", features["y_lag_168h"].loc[ml.index].notna().all(),
        f"first target hour {ml.index.min()}, {len(features) - len(ml)} rows dropped")
    return pd.DataFrame(checks)


def airport_interpolation(raw, columns=AIRPORT_WEATHER + ["T1", "RH_1", "T6"]):
    """Share of clock hours whose six 10-minute readings change by equal steps (a straight line).
    Near 1.0 means values were interpolated between hourly observations; real sensors are much lower."""
    out = {}
    for col in columns:
        steps = raw[col].diff().round(6)
        hours = steps.groupby(raw.index.floor("h")).agg(lambda s: s.iloc[1:].nunique() <= 1)
        out[col] = round(float(hours.mean()), 3)
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    groups = json.loads((PROCESSED / "feature_groups.json").read_text())

    # 1. Raw quality: all rows
    raw = load_raw()
    audit = audit_raw(raw)
    num = raw.select_dtypes("number")
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    stats = num.describe().T.assign(
        skew=num.skew(), missing=num.isna().sum(),
        iqr_outliers=((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).sum(),
        z_outliers=((num - num.mean()).abs() > 3 * num.std()).sum())
    stats.round(4).to_csv(TAB / "raw_column_stats.csv")

    # 2. Rebuild everything and compare with the committed files
    hourly = to_hourly(raw)
    features = build_features(hourly)
    ml = ml_ready(features)
    repro = reproduction(hourly, features)
    repro.to_csv(TAB / "reproduction_check.csv", index=False)

    # 3. Split and leakage
    dev, test, splits = split_table(ml)
    splits.to_csv(TAB / "split_summary.csv", index=False)
    leak = leakage_checks(hourly, features, ml, dev, test, groups)
    leak.to_csv(TAB / "leakage_checks.csv", index=False)

    # Development hours only from here on
    hdev = hourly[(hourly.index < test.index.min()) & hourly["y_kwh"].notna()].copy()
    local = local_clock(hdev.index)
    hdev["local_hour"], hdev["weekday"] = local.hour, local.dayofweek
    hdev["weekend"] = np.where(hdev["weekday"] >= 5, "weekend", "weekday")
    # 4. Distribution of the target: the 2,497 development model rows, as in Part 3 (p90 = peak threshold)
    y = dev["y_kwh"]
    quant = y.quantile([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    y_iqr = y.quantile(0.75) - y.quantile(0.25)
    target = {"hours": int(len(y)), "mean": y.mean(), "std": y.std(), "min": y.min(), "max": y.max(),
              "skew": y.skew(), **{f"p{int(q * 100)}": v for q, v in quant.items()},
              "iqr_outliers_high": int((y > y.quantile(0.75) + 1.5 * y_iqr).sum())}
    pd.Series(target).round(4).to_csv(TAB / "target_distribution.csv", header=["value"])

    # 5. Patterns
    hour_profile = hdev.pivot_table(index="local_hour", columns="weekend", values="y_kwh", aggfunc="mean")
    hour_profile["all"] = hdev.groupby("local_hour")["y_kwh"].mean()
    hour_profile.round(4).to_csv(TAB / "hourly_profile.csv")
    weekday_profile = hdev.groupby("weekday")["y_kwh"].agg(["mean", "median", "std", "count"])
    weekday_profile.index = [DAYS[d] for d in weekday_profile.index]
    weekday_profile.round(4).to_csv(TAB / "weekday_profile.csv")
    day_hour = hdev.pivot_table(index="weekday", columns="local_hour", values="y_kwh", aggfunc="mean")
    daily = hdev["y_kwh"].resample("D").sum()
    weekly = hdev["y_kwh"].resample("W-SUN").sum()
    acf = pd.Series({k: hdev["y_kwh"].autocorr(k) for k in range(1, 171)}, name="autocorrelation")
    acf.round(4).to_csv(TAB / "autocorrelation.csv", index_label="lag_hours")

    # 6. Correlations (development rows only)
    sensors = ["y_kwh", "lights_wh"] + TEMPERATURES + HUMIDITIES + AIRPORT_WEATHER + RANDOM_COLUMNS
    sensor_corr = hdev[sensors].corr()
    sensor_corr.round(3).to_csv(TAB / "sensor_correlation.csv")
    primary = [f for g in "ABCD" for f in groups[g]]
    feat_corr = dev[["y_kwh"] + primary].corr()
    feat_corr.round(3).to_csv(TAB / "feature_correlation.csv")
    group_of = {f: g for g in "ABCD" for f in groups[g]}
    ft = pd.DataFrame({"group": pd.Series(group_of), "pearson": dev[primary].corrwith(dev["y_kwh"]),
                       "spearman": dev[primary].corrwith(dev["y_kwh"], method="spearman")})
    ft = ft.reindex(ft["pearson"].abs().sort_values(ascending=False).index)
    ft.round(4).to_csv(TAB / "feature_target_correlation.csv", index_label="feature")
    redundant = (feat_corr.loc[primary, primary].where(np.triu(np.ones((40, 40), bool), 1)).stack()
                 .loc[lambda s: s.abs() >= 0.9].sort_values(ascending=False))
    redundant.round(4).to_csv(TAB / "highly_correlated_feature_pairs.csv",
                              index_label=["feature_a", "feature_b"], header=["pearson"])

    # 7. DST evidence and weather interpolation
    before = hourly.loc[DST_START - pd.Timedelta(days=21):DST_START, "y_kwh"]
    after = hourly.loc[DST_START:DST_START + pd.Timedelta(days=21), "y_kwh"]
    prof_b, prof_a = before.groupby(before.index.hour).mean(), after.groupby(after.index.hour).mean()
    # Compare the before-profile at hour h with the after-profile at h-1, h and h+1 (file clock)
    dst_shift = {name: round(float(prof_b.corr(prof_a.shift(s))), 3) for name, s in
                 [("after_1h_earlier", 1), ("no_shift", 0), ("after_1h_later", -1)]}
    interp = airport_interpolation(raw)

    # ---------------- figures ----------------
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(ml.index, ml["y_kwh"], lw=0.5, color="0.3")
    ax.axvspan(test.index.min(), test.index.max(), color="tab:orange", alpha=0.15, label="final test (624 h)")
    for f_no, (_, va) in enumerate(TimeSeriesSplit(n_splits=N_FOLDS).split(dev), start=1):
        ax.axvspan(dev.index[va[0]], dev.index[va[-1]], color="tab:blue", alpha=0.06 * f_no,
                   label=f"validation fold {f_no}")
    ax.set(ylabel="kWh", title="Hourly appliance energy and the chronological split")
    ax.legend(fontsize=7, loc="upper left")
    save(fig, "01_timeseries_and_split")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].hist(y, bins=60, color="tab:blue")
    axes[0].set(xlabel="kWh", ylabel="hours", title=f"Target distribution (skew {y.skew():.2f})")
    axes[0].axvline(quant[0.9], color="tab:red", ls="--", label=f"90th percentile {quant[0.9]:.2f}")
    axes[0].legend(fontsize=7)
    axes[1].hist(np.log(y), bins=60, color="tab:green")
    axes[1].set(xlabel="log(kWh)", title="Same, log scale")
    save(fig, "02_target_distribution")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    for col, style in [("weekday", "-"), ("weekend", "--")]:
        ax.plot(hour_profile.index, hour_profile[col], style, marker="o", ms=3, label=col)
    ax.set(xlabel="local hour of day", ylabel="mean kWh", title="Daily pattern", xticks=range(0, 24, 2))
    ax.legend()
    save(fig, "03_hourly_profile")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(weekday_profile.index, weekday_profile["mean"], yerr=weekday_profile["std"] / np.sqrt(
        weekday_profile["count"]), color="tab:purple", capsize=3)
    ax.set(ylabel="mean kWh per hour", title="Weekly pattern (± standard error)")
    save(fig, "04_weekday_profile")

    fig, ax = plt.subplots(figsize=(10, 3.2))
    im = ax.imshow(day_hour, aspect="auto", cmap="viridis")
    ax.set(yticks=range(7), yticklabels=DAYS, xticks=range(0, 24, 2), xlabel="local hour",
           title="Mean kWh by weekday and hour")
    fig.colorbar(im, ax=ax, label="kWh")
    save(fig, "05_weekday_hour_heatmap")

    fig, axes = plt.subplots(2, 1, figsize=(10, 5))
    axes[0].plot(daily.index, daily, color="tab:blue")
    axes[0].set(ylabel="kWh per day", title="Daily and weekly totals (development period)")
    axes[1].bar(weekly.index, weekly, width=5, color="tab:cyan")
    axes[1].set(ylabel="kWh per week")
    save(fig, "06_daily_weekly_totals")

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(acf.index, acf, width=0.8, color="0.6")
    ax.bar(ENERGY_LAGS, acf.loc[ENERGY_LAGS], width=1.5, color="tab:red", label="lags used as features")
    ax.set(xlabel="lag (hours)", ylabel="autocorrelation", title="How hourly energy relates to its own past")
    ax.legend()
    save(fig, "07_autocorrelation")

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.colorbar(heatmap(ax, sensor_corr, sensors, "Correlation: energy, lights and sensors (same hour)"), ax=ax)
    save(fig, "08_sensor_correlation_heatmap")

    fig, ax = plt.subplots(figsize=(10, 9))
    fig.colorbar(heatmap(ax, feat_corr, ["y_kwh"] + primary, "Correlation: target and 40 features"), ax=ax)
    save(fig, "09_feature_correlation_heatmap")

    top = ft.head(20).iloc[::-1]
    colors = {"A": "tab:green", "B": "tab:orange", "C": "tab:blue", "D": "tab:purple"}
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top["pearson"], color=[colors[g] for g in top["group"]])
    ax.set(xlabel="Pearson r with y_kwh", title="Top 20 features by |correlation| (green A, orange B, blue C, purple D)")
    ax.tick_params(axis="y", labelsize=7)
    save(fig, "10_feature_target_correlation")

    show = ["y_lag_1h", "y_lag_24h", "y_lag_168h", "y_roll_mean_3h", "y_roll_std_24h", "y_change_1h",
            "hour_sin", "hour_cos", "T2_lag_1h", "RH_1_lag_1h", "T6_lag_1h", "lights_lag_1h_wh"]
    fig, axes = plt.subplots(3, 4, figsize=(12, 7))
    for ax, col in zip(axes.flat, show):
        ax.hist(dev[col], bins=40, color=colors[group_of[col]])
        ax.set_title(f"{col} ({group_of[col]})", fontsize=8)
    fig.suptitle("Feature distributions (development rows)")
    save(fig, "11_feature_distributions")

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.boxplot([hdev.loc[hdev["local_hour"] == h, "y_kwh"] for h in range(24)], tick_labels=range(24),
               flierprops={"ms": 2})
    ax.set(xlabel="local hour", ylabel="kWh", title="Spread and outliers by hour (peaks are real use, kept)")
    save(fig, "12_outliers_by_hour")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(prof_b.index, prof_b, marker="o", ms=3, label="3 weeks before 27 Mar")
    ax.plot(prof_a.index, prof_a, marker="o", ms=3, label="3 weeks after 27 Mar")
    ax.set(xlabel="file-clock hour", ylabel="mean kWh", xticks=range(0, 24, 2),
           title=f"Daylight saving: profile correlation by shift {dst_shift}")
    ax.legend()
    save(fig, "13_dst_profile_shift")

    day = raw.loc["2016-01-12", "T_out"]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(day.index, day, marker=".", ms=4)
    ax.set(ylabel="°C", title=f"Airport T_out on 12 Jan: straight lines between hours "
                              f"({interp['T_out']:.0%} of hours linear)")
    save(fig, "14_airport_interpolation")

    summary = {
        "raw_audit": audit,
        "hourly": {"hours_in_range": int(len(hourly)), "complete_hours": int(hourly["y_kwh"].notna().sum()),
                   "ml_ready_rows": int(len(ml)),
                   "rows_dropped": f"{len(features) - len(ml)} (168 warm-up + 1 incomplete hour)"},
        "reproduction_all_identical": bool(repro["identical"].all()),
        "leakage_checks_passed": f"{int(leak['passed'].sum())}/{len(leak)}",
        "eda_period": f"{hdev.index.min()} to {hdev.index.max()} ({len(hdev)} development hours)",
        "target_development": {k: round(float(v), 4) for k, v in target.items()},
        "peak_hour_weekday": int(hour_profile["weekday"].idxmax()),
        "peak_hour_weekend": int(hour_profile["weekend"].idxmax()),
        "highest_weekday": weekday_profile["mean"].idxmax(),
        "lowest_weekday": weekday_profile["mean"].idxmin(),
        "autocorrelation_at_feature_lags": acf.loc[ENERGY_LAGS].round(3).to_dict(),
        "top_feature_target_pearson": ft["pearson"].head(5).round(3).to_dict(),
        "rv_vs_target_pearson": hdev[RANDOM_COLUMNS].corrwith(hdev["y_kwh"]).round(4).to_dict(),
        "highly_correlated_feature_pairs": int(len(redundant)),
        "dst_profile_correlation_by_shift": dst_shift,
        "straight_line_hours_share": interp,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    for path in [*TAB.glob("*.csv"), OUT / "summary.json"]:  # Windows writes CRLF; keep the repo LF
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    print(json.dumps(summary, indent=2, default=str))
    if not (repro["identical"].all() and leak["passed"].all()):
        raise SystemExit("Some reproduction or leakage checks failed; see results/part1/tables.")


if __name__ == "__main__":
    main()
