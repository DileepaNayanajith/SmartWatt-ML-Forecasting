"""Past-only forecasting features and feature definitions (Part 1).

Row = one target hour H (index = start of H); y_kwh = appliance energy during H.
Leakage rule: every feature uses only hours that finished before H began, i.e.
values shifted by >= 1 hour on a regular hourly index. Rebuilds
hourly_features_all_rows.csv, hourly_features.csv and diagnostic_features.csv.
"""

import numpy as np
import pandas as pd

from src.preprocessing import AIRPORT_WEATHER, HUMIDITIES, RANDOM_COLUMNS, TEMPERATURES

ENERGY_LAGS = [1, 2, 3, 6, 12, 24, 168]   # last hours, half a day, same hour yesterday / last week
ROLL_WINDOWS = [3, 6, 24]
# Belgium moved clocks forward on 2016-03-27 02:00. The file clock does not (data_quality_log.json,
# clock_shift_evidence), so local wall-clock time = file clock + 1 h from then on.
DST_START = pd.Timestamp("2016-03-27 02:00")
INDOOR_T = [c for c in TEMPERATURES if c != "T6"]
INDOOR_RH = [c for c in HUMIDITIES if c != "RH_6"]
WARMUP_HOURS = max(ENERGY_LAGS)

FORMULAS = {
    "y_lag_{k}h": "y(H-k), energy of the k-th completed hour before H",
    "y_roll_mean_{w}h": "mean of y(H-1) ... y(H-w)",
    "y_roll_std_{w}h": "sample std (ddof=1) of y(H-1) ... y(H-w)",
    "y_change_1h": "y(H-1) - y(H-2)",
    "hour_sin / hour_cos": "sin / cos(2*pi*local_hour(H)/24), local_hour = file hour + 1 h after DST",
    "is_weekend": "1 if local day of H is Saturday or Sunday, known in advance",
    "{T|RH}_{i}_lag_1h": "hourly mean of sensor i during H-1",
    "indoor_T_change_1h": "mean indoor T (T1-T9 without T6) at H-1 minus at H-2",
    "indoor_RH_change_1h": "mean indoor RH (RH_1-RH_9 without RH_6) at H-1 minus at H-2",
    "T6_change_1h": "T6(H-1) - T6(H-2), on-site outdoor temperature",
    "lights_lag_1h_wh": "lighting energy (Wh) during H-1",
    "lights_change_1h_wh": "lights(H-1) - lights(H-2)",
    "{weather}_lag_2h": "airport weather of H-2 only (diagnostic; hourly data interpolated to 10 min)",
    "rv{1,2}_lag_1h": "random control of H-1 (diagnostic negative control)",
}


def local_clock(index):
    """Household wall-clock time for calendar features."""
    return index + pd.to_timedelta((index >= DST_START).astype(int), unit="h")


def build_features(hourly):
    """All 40 primary features for every hour, plus y_kwh first (= hourly_features_all_rows.csv)."""
    if not hourly.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("shift(k) means 'k hours earlier' only on a gap-free hourly index")
    y = hourly["y_kwh"]
    past = y.shift(1)  # rolling windows start at H-1, so hour H is never inside them
    f = pd.DataFrame({"y_kwh": y})
    for k in ENERGY_LAGS:
        f[f"y_lag_{k}h"] = y.shift(k)
    for w in ROLL_WINDOWS:
        f[f"y_roll_mean_{w}h"] = past.rolling(w).mean()
        f[f"y_roll_std_{w}h"] = past.rolling(w).std()
    f["y_change_1h"] = y.shift(1) - y.shift(2)
    local = local_clock(hourly.index)
    f["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    f["is_weekend"] = (local.dayofweek >= 5).astype(float)
    for c in TEMPERATURES + HUMIDITIES:
        f[f"{c}_lag_1h"] = hourly[c].shift(1)
    for name, series in [("indoor_T", hourly[INDOOR_T].mean(axis=1)),
                         ("indoor_RH", hourly[INDOOR_RH].mean(axis=1)), ("T6", hourly["T6"])]:
        f[f"{name}_change_1h"] = series.shift(1) - series.shift(2)
    f["lights_lag_1h_wh"] = hourly["lights_wh"].shift(1)
    f["lights_change_1h_wh"] = hourly["lights_wh"].shift(1) - hourly["lights_wh"].shift(2)
    return f.rename_axis("target_hour")  # a copy: never rename the caller's index


def build_diagnostics(hourly):
    """Diagnostic-only columns (groups E and RV); never part of the primary model."""
    d = pd.DataFrame(index=hourly.index)
    for c in AIRPORT_WEATHER:
        d[f"{c}_lag_2h"] = hourly[c].shift(2)
    for c in RANDOM_COLUMNS:
        d[f"{c}_lag_1h"] = hourly[c].shift(1)
    return d.rename_axis("target_hour")


def ml_ready(features):
    """Rows with a target and all 40 features: drops the 168-hour warm-up and incomplete hours."""
    return features.dropna()
