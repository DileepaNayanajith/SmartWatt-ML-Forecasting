"""Offline handover tests; run with python -m unittest discover -s tests -p test_part1_handover.py."""
import json
import unittest

import numpy as np
import pandas as pd

from src.features import build_features, local_clock
from src.part1_verify import (PROCESSED, check_hashes, read_table, same_frame,
                              validate_contract, verify)
from src.preprocessing import (AIRPORT_WEATHER, HUMIDITIES, RANDOM_COLUMNS,
                               TEMPERATURES, to_hourly)


class HandoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hourly = read_table("hourly_clean.csv")
        cls.ml = read_table("hourly_features.csv")
        cls.diagnostic = read_table("diagnostic_features.csv")
        cls.groups = json.loads((PROCESSED / "feature_groups.json").read_text())

    def test_all_frozen_hashes(self):
        self.assertEqual(len(check_hashes()), 7)

    def test_end_to_end_handover(self):
        result = verify()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["checks"]["prefix_invariance_origins"], 6)
        self.assertEqual(result["checks"]["independent_formula_rows"], 6)
        self.assertEqual([f["train_rows"] for f in result["development_fold_target_summary"]],
                         [625, 1249, 1873])

    def test_wrong_timestamp_rejected(self):
        shifted = self.diagnostic.copy()
        shifted.index += pd.Timedelta(hours=1)
        with self.assertRaises(ValueError):
            validate_contract(self.hourly, self.ml, shifted, self.groups)

    def test_wrong_feature_order_rejected(self):
        with self.assertRaises(ValueError):
            validate_contract(self.hourly, self.ml.iloc[:, ::-1], self.diagnostic, self.groups)

    def test_nonfinite_rejected(self):
        corrupted = self.ml.copy()
        corrupted.iloc[0, 1] = np.inf
        with self.assertRaises(ValueError):
            validate_contract(self.hourly, corrupted, self.diagnostic, self.groups)

    def test_feature_rebuild_rejects_hour_gap(self):
        with self.assertRaises(ValueError):
            build_features(self.hourly.drop(self.hourly.index[100]))

    def test_frame_comparison_rejects_timestamp_disagreement(self):
        shifted = self.ml.copy()
        shifted.index += pd.Timedelta(hours=1)
        with self.assertRaises(AssertionError):
            same_frame(shifted, self.ml)

    def test_hourly_units_and_incomplete_hour(self):
        idx = pd.date_range("2016-01-11 17:00", periods=13, freq="10min")
        cols = ["Appliances", "lights"] + TEMPERATURES + HUMIDITIES + AIRPORT_WEATHER + RANDOM_COLUMNS
        raw = pd.DataFrame(1., index=idx, columns=cols)
        raw["Appliances"] = 60.
        hourly = to_hourly(raw)
        self.assertAlmostEqual(hourly.y_kwh.iloc[0], .36)
        self.assertEqual(hourly.lights_wh.iloc[0], 6)
        self.assertEqual(hourly.T1.iloc[0], 1.)
        self.assertEqual(hourly.n_readings.tolist(), [6, 6, 1])
        self.assertTrue(hourly.iloc[-1].drop("n_readings").isna().all())

    def test_calendar_dst_boundary(self):
        idx = pd.DatetimeIndex(["2016-03-27 01:00", "2016-03-27 02:00"])
        self.assertEqual(list(local_clock(idx).hour), [1, 3])


if __name__ == "__main__":
    unittest.main()
