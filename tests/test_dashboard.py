import numpy as np
import pandas as pd
import pytest

from dashboard import replay

model, meta = replay.load_model()
needs_model = pytest.mark.skipif(model is None, reason="run the Part 3 refit command first")


@needs_model
def test_replay_matches_part3_final_predictions():
    df = replay.load_features()
    test = df[df.period == "final test"]
    X, notes = replay.prepare_inputs(test, meta["features"])
    recorded = pd.read_csv(replay.FINAL_DIR / "final_test_predictions.csv")
    assert notes == [] and len(test) == len(recorded) == 624
    np.testing.assert_allclose(replay.predict(model, X), recorded["pred_kwh"], rtol=1e-9)
    np.testing.assert_allclose(test["y_kwh"], recorded["actual_kwh"])


@needs_model
def test_missing_invalid_and_delayed_inputs_still_forecast():
    df = replay.load_features().iloc[2497:2500]
    features = meta["features"]
    df.loc[df.index[0], "y_lag_1h"] = -1.0          # invalid energy value
    X, notes = replay.prepare_inputs(df, features, missing=["y_lag_24h"], delayed=True)
    assert X["y_lag_24h"].isna().all()
    assert X[[f for f in features if f.startswith("y_")]].iloc[0].isna().all()  # no earlier hour in table
    assert X["hour_sin"].notna().all()               # calendar is known in advance, never delayed
    assert len(notes) == 3                           # delayed + invalid + missing
    pred = replay.predict(model, X)
    assert np.isfinite(pred).all()


def test_invalid_value_marked_missing():
    df = pd.DataFrame({"y_lag_1h": [-0.5, 0.3], "y_change_1h": [-0.2, 0.1], "hour_sin": [0.0, np.inf]})
    X, notes = replay.prepare_inputs(df, list(df.columns))
    assert X["y_lag_1h"].isna().tolist() == [True, False]
    assert X["y_change_1h"].tolist() == [-0.2, 0.1]   # a change can legitimately be negative
    assert X["hour_sin"].isna().tolist() == [False, True]
    assert notes == ["2 invalid value(s) treated as missing"]


def test_metrics():
    m = replay.metrics([1.0, 2.0, 3.0], [1.0, 2.0, 2.0])
    assert m["MAE"] == pytest.approx(1 / 3)
    assert m["RMSE"] == pytest.approx(np.sqrt(1 / 3))
    assert m["R2"] == pytest.approx(0.5)
    assert replay.metrics([1.0], [1.0])["R2"] is None
    assert replay.metrics([], [])["n"] == 0
