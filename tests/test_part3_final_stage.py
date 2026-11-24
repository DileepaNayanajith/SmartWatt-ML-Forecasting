"""SIMULATED final-stage control-flow check; never opens the real holdout."""
import json
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from src.evaluation_final import lock_selection
from src import part3


def test_final_stage_reports_locked_baseline_once(simulated, tmp_path, monkeypatch):
    data, _, _, _ = simulated
    data = data.copy()
    data["y_lag_1h"] = data.energy_lag
    features = ["energy_lag", "temperature"]
    development, holdout = data.iloc[:112], data.iloc[112:]
    estimator = Ridge(alpha=10)
    # Deliberate mocked real-input attestation to exercise the gate in a
    # temporary test directory. These values are always simulated.
    selection = {"simulated": False, "selected_model": "Ridge", "selected_baseline": "Persistence"}
    lock_selection(tmp_path/"selection_lock.json", selection=selection, estimator=estimator,
                   features=features, development_end=str(development.index[-1]),
                   test_start=str(holdout.index[0]), data_provenance="MOCK SIMULATED",
                   feature_contract="SIMULATED SOFTWARE TEST")
    monkeypatch.setattr(part3, "assert_inputs_unchanged", lambda root: None)
    monkeypatch.setattr(part3, "load_development", lambda: (development, {}))
    monkeypatch.setattr(part3, "tuned_pipelines", lambda: {"Ridge": estimator})
    calls = []
    def load_test(manifest, columns):
        calls.append(1)
        return holdout[columns + ["actual_kwh"]]
    monkeypatch.setattr(part3, "load_holdout", load_test)
    part3.final_stage(tmp_path)
    comparison = json.loads((tmp_path/"final/baseline_comparison.json").read_text())
    expected = np.mean(abs(holdout.actual_kwh - holdout.y_lag_1h))
    assert comparison["baseline_scores"]["MAE"] == pytest.approx(expected)
    predicted = pd.read_csv(tmp_path/"final/final_test_predictions.csv")
    assert len(predicted) == len(holdout)
    assert "baseline_pred_kwh" in predicted
    with pytest.raises(FileExistsError):
        part3.final_stage(tmp_path)
    assert calls == [1]
