from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def test_expected_artifacts_exist():
    expected = [
        "polymer_dielectric_master.parquet",
        "polymer_dielectric_master.csv",
        "experimental_dataset.parquet",
        "computational_dataset.parquet",
        "ml_features.parquet",
        "feature_groups.yaml",
    ]
    assert all((PROCESSED / name).exists() for name in expected)


def test_ml_feature_contract():
    ml = pd.read_parquet(PROCESSED / "ml_features.parquet")
    fp_columns = [column for column in ml if column.startswith("FP_")]
    descriptor_columns = [
        "MolWt",
        "TPSA",
        "LogP",
        "NumHDonors",
        "NumHAcceptors",
        "NumRotatableBonds",
        "RingCount",
        "HeavyAtomCount",
        "FractionCSP3",
    ]
    assert len(fp_columns) == 1024
    assert fp_columns[0] == "FP_0000"
    assert fp_columns[-1] == "FP_1023"
    assert set(ml[fp_columns].stack().unique()).issubset({0, 1})
    assert all(column in ml for column in descriptor_columns)
    assert ml[descriptor_columns].notna().all().all()
    assert ml["dielectric_constant"].notna().all()
    assert ml["canonical_structure"].notna().all()
    assert ml["polymer_group_id"].notna().all()
    assert ml["source_id"].notna().all()
    assert ml["source_file"].notna().all()
    assert ml["source_row_id"].notna().all()
    assert ml["experimental_or_computational"].isin(["experimental", "computational"]).all()


def test_targets_are_explicitly_typed():
    master = pd.read_parquet(PROCESSED / "polymer_dielectric_master.parquet")
    assert master["dielectric_constant"].notna().all()
    assert master["dielectric_type"].notna().all()
    assert master["experimental_or_computational"].notna().all()
    computed_components = master["dielectric_type"].isin(
        [
            "electronic_dielectric_constant",
            "ionic_dielectric_constant",
            "total_dielectric_constant",
        ]
    )
    assert master.loc[computed_components, "experimental_or_computational"].eq("computational").all()
    assert master["record_id"].is_unique
    assert master["polymer_id"].notna().all()
    assert master["source_id"].notna().all()
    assert master["source_dataset"].notna().all()
    assert master["source_url"].notna().all()
    assert master["source_file"].notna().all()
    assert master["source_row_id"].notna().all()
    assert master["license"].notna().all()
    assert not master["exact_duplicate_within_source"].fillna(False).any()


def test_feature_metadata_matches_table():
    ml = pd.read_parquet(PROCESSED / "ml_features.parquet")
    with (PROCESSED / "feature_groups.yaml").open(encoding="utf-8") as handle:
        groups = yaml.safe_load(handle)
    assert len(groups["fingerprint"]) == 1024
    assert len(groups["continuous"]) == 9
    assert set(groups["fingerprint"]).issubset(ml.columns)
    assert set(groups["continuous"]).issubset(ml.columns)
    assert groups["target"] == ["dielectric_constant"]


def test_source_specific_counts_before_structure_filtering():
    normalized = pd.read_parquet(ROOT / "data" / "interim" / "normalized_records.parquet")
    counts = normalized.groupby("source_id").size().to_dict()
    assert counts["openpoly"] == 885
    assert counts["opecm"] == 502
    assert counts["happy"] == 56
    assert counts["hysonlab_soft_high_k"] == 35
    assert counts["polymer_cif_dryad"] == 3219


def test_fixed_holdout_is_group_disjoint_and_target_hidden():
    split_root = ROOT / "data" / "splits" / "experimental_dielectric"
    train = pd.read_parquet(split_root / "train.parquet")
    validation = pd.read_parquet(split_root / "validation.parquet")
    test_features = pd.read_parquet(split_root / "test_features.parquet")
    answers = pd.read_csv(
        ROOT / "data" / "holdout_answers" / "DO_NOT_USE_FOR_TRAINING_test_targets.csv"
    )
    manifest = pd.read_csv(split_root / "split_manifest.csv")

    train_groups = set(train["polymer_group_id"])
    validation_groups = set(validation["polymer_group_id"])
    test_groups = set(test_features["polymer_group_id"])
    assert train_groups.isdisjoint(validation_groups)
    assert train_groups.isdisjoint(test_groups)
    assert validation_groups.isdisjoint(test_groups)
    assert "dielectric_constant" in train
    assert "dielectric_constant" in validation
    assert "dielectric_constant" not in test_features
    assert answers["dielectric_constant"].notna().all()
    assert set(test_features["record_id"]) == set(answers["record_id"])
    assert manifest["record_id"].is_unique
    assert set(manifest["split"]) == {"train", "validation", "test"}
    assert len(manifest) == len(train) + len(validation) + len(test_features)
