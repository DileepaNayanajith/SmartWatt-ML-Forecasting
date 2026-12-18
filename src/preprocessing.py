"""Hourly aggregation, unit checks and target preparation (Part 1).

Rebuilds part1_output/data/processed/hourly_clean.csv from the raw UCI file
energydata_complete.csv using the rules recorded in data_quality_log.json.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_PATH = Path("data/raw/energydata_complete.csv")
READINGS_PER_HOUR = 6          # one reading every 10 minutes
SUM_COLUMNS = ["Appliances", "lights"]   # energy in Wh: add up
RANDOM_COLUMNS = ["rv1", "rv2"]          # artificial noise added by the dataset authors
TEMPERATURES = [f"T{i}" for i in range(1, 10)]     # T6 is the on-site outdoor sensor
HUMIDITIES = [f"RH_{i}" for i in range(1, 10)]     # RH_6 is the on-site outdoor sensor
AIRPORT_WEATHER = ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]
# Column order of the committed hourly_clean.csv
HOURLY_COLUMNS = (["y_kwh", "lights_wh", "n_readings"] + TEMPERATURES + HUMIDITIES
                  + AIRPORT_WEATHER + RANDOM_COLUMNS)


def load_raw(path=RAW_PATH):
    """Raw 10-minute readings indexed by timestamp (file clock, no timezone in the source)."""
    return pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()


def audit_raw(raw):
    """Data-quality facts about the raw file. Raises if the clock is not a clean 10-minute grid."""
    steps = raw.index.to_series().diff().dropna()
    audit = {
        "rows": int(len(raw)),
        "columns": int(raw.shape[1] + 1),  # + the date column used as index
        "first_timestamp": str(raw.index.min()),
        "last_timestamp": str(raw.index.max()),
        "missing_values": int(raw.isna().sum().sum()),
        "duplicate_timestamps": int(raw.index.duplicated().sum()),
        "duplicate_rows": int(raw.reset_index().duplicated().sum()),
        "steps_not_10_minutes": int((steps != pd.Timedelta(minutes=10)).sum()),
        "appliances_negative": int((raw["Appliances"] < 0).sum()),
        "appliances_not_multiple_of_10": int((raw["Appliances"] % 10 != 0).sum()),
    }
    if audit["duplicate_timestamps"] or audit["steps_not_10_minutes"]:
        raise ValueError(f"Raw clock is not a clean 10-minute grid: {audit}")
    return audit


def to_hourly(raw):
    """Aggregate 10-minute readings to clock hours.

    y_kwh     = sum of the six Appliances readings (Wh) / 1000
    lights_wh = sum of the six lights readings (Wh)
    others    = hourly mean (temperature, humidity, weather, rv1, rv2)
    An hour with fewer than six readings is set entirely to NaN and never imputed.
    """
    grouped = raw.resample("h")
    hourly = grouped.mean()
    hourly["lights"] = grouped["lights"].sum()
    hourly.insert(0, "y_kwh", grouped["Appliances"].sum() / 1000)
    hourly.insert(1, "lights_wh", hourly.pop("lights"))
    hourly.insert(2, "n_readings", grouped["Appliances"].count())
    hourly = hourly[HOURLY_COLUMNS]
    incomplete = hourly["n_readings"] < READINGS_PER_HOUR
    hourly.loc[incomplete, hourly.columns.drop("n_readings")] = np.nan
    hourly.index.name = "hour"
    return hourly
