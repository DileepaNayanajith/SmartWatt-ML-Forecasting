"""Real handoff checks read development only; never evaluate final-test targets."""
import numpy as np
import pandas as pd
from src.part3_handoff import (load_development, feature_sets, prepare_predictions,
                               tuned_pipelines, file_clock_index)
from src.evaluate import evaluate


def test_real_part2_predictions_match_development():
    development, manifest = load_development()
    predictions, training = prepare_predictions(development, manifest)
    assert len(development) == 2497
    assert manifest["test_rows"] == 624
    assert len(predictions) == 8 * 3 * 624
    tables, decision = evaluate(predictions, manifest, training)
    source = pd.read_csv("results/training_results.csv")
    for row in source.itertuples():
        name = row.model.replace(" ", "")
        measured = tables["validation_summary"].set_index("model").loc[name]
        np.testing.assert_allclose(measured.MAE_mean, row.cv_mae_kwh, rtol=0, atol=1e-12)
    assert decision["simulated"] is False


def test_feature_groups_and_selected_parameters():
    sets, _ = feature_sets()
    assert [len(sets[name]) for name in ("A", "AB", "ABC", "ABCD")] == [14, 17, 38, 40]
    assert tuned_pipelines()["RandomForest"].get_params()["model__max_depth"] == 10


def test_upstream_clock_convention_across_dst():
    # Explicit Part 1 convention: continuous file clock, changing local calendar.
    index = file_clock_index(["2016-03-27 01:00", "2016-03-27 02:00", "2016-03-27 03:00"])
    assert index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert list(index.tz_convert("Europe/Brussels").hour) == [1, 3, 4]
