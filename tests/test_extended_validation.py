from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "extended_validation_seed42"


def test_extended_holdout_and_ablation_outputs():
    if not (EXPERIMENT / "results" / "holdout_predictions.csv").exists():
        pytest.skip("Public release excludes row-level predictions; run the extended experiment locally.")
    holdout = pd.read_csv(EXPERIMENT / "results" / "holdout_results.csv")
    predictions = pd.read_csv(EXPERIMENT / "results" / "holdout_predictions.csv")
    ablation = pd.read_csv(EXPERIMENT / "results" / "ablation_results.csv")
    assert set(holdout["model"]) == {
        "Ridge",
        "Random Forest",
        "XGBoost",
        "MLP",
        "Hybrid MLP-KAN",
    }
    assert len(predictions) == 84
    prediction_columns = [column for column in predictions if column.endswith("_prediction")]
    assert len(prediction_columns) == 5
    assert np.isfinite(predictions[prediction_columns].to_numpy()).all()
    counts = ablation.set_index("model")["num_parameters"]
    relative_difference = abs(counts["Parameter-matched MLP"] - counts["Hybrid MLP-KAN"]) / counts["Hybrid MLP-KAN"]
    assert relative_difference < 0.01


def test_group_cv_is_complete_and_holdout_excluded():
    if not (EXPERIMENT / "splits" / "cv_fold_manifest.csv").exists():
        pytest.skip("Public release excludes split manifests; run the extended experiment locally.")
    raw = pd.read_csv(EXPERIMENT / "results" / "cross_validation_results.csv")
    manifest = pd.read_csv(EXPERIMENT / "splits" / "cv_fold_manifest.csv")
    assert len(raw) == 25
    assert (raw.groupby("model")["fold"].nunique() == 5).all()
    assert len(manifest) == 472
    assert manifest["record_id"].is_unique
    fixed_test = pd.read_parquet(
        ROOT / "data" / "splits" / "experimental_dielectric" / "test_features.parquet"
    )
    assert set(manifest["record_id"]).isdisjoint(set(fixed_test["record_id"]))


def test_structure_split_and_leakage_audit():
    summary = json.loads(
        (EXPERIMENT / "splits" / "structure_split_summary.json").read_text()
    )
    audit = json.loads((EXPERIMENT / "results" / "data_leakage_audit.json").read_text())
    assert summary["cluster_overlap_count"] == 0
    assert max(summary["maximum_cross_split_tanimoto"].values()) < 0.70
    assert sum(summary["rows"].values()) == 556
    assert all(value == 0 for value in audit["fixed_split_exact_structure_overlap"].values())
    assert all(value == 0 for value in audit["fixed_split_polymer_group_overlap"].values())
    assert audit["test_target_columns_present_in_feature_file"] == []
    assert audit["rows_deleted_as_duplicates_or_outliers"] == 0
