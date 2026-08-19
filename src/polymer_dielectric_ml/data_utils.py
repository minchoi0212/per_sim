from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


TARGET_COLUMN = "dielectric_constant"
DESCRIPTOR_COLUMNS = [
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
FINGERPRINT_COLUMNS = [f"FP_{index:04d}" for index in range(1024)]
OPTIONAL_CONDITION_COLUMNS = ["log10_frequency_hz", "temperature_k"]


@dataclass
class FixedSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test_features: pd.DataFrame


@dataclass
class ModelMatrices:
    train_all: np.ndarray
    validation_all: np.ndarray
    test_all: np.ndarray
    train_fp: np.ndarray
    validation_fp: np.ndarray
    test_fp: np.ndarray
    train_continuous: np.ndarray
    validation_continuous: np.ndarray
    test_continuous: np.ndarray
    all_feature_names: list[str]
    continuous_feature_names: list[str]


class FeaturePreprocessor:
    """Fit continuous preprocessing on train only; leave binary Morgan bits unchanged."""

    def __init__(self) -> None:
        self.raw_continuous_columns: list[str] = []
        self.continuous_feature_names: list[str] = []
        self.imputer = SimpleImputer(strategy="median", add_indicator=True)
        self.scaler = StandardScaler()

    def fit(self, train: pd.DataFrame) -> "FeaturePreprocessor":
        _validate_feature_schema(train)
        usable_conditions = [
            column
            for column in OPTIONAL_CONDITION_COLUMNS
            if column in train and pd.to_numeric(train[column], errors="coerce").notna().any()
        ]
        self.raw_continuous_columns = DESCRIPTOR_COLUMNS + usable_conditions
        raw = train[self.raw_continuous_columns].apply(pd.to_numeric, errors="coerce")
        imputed = self.imputer.fit_transform(raw)
        self.scaler.fit(imputed)
        indicator_names = [
            f"{self.raw_continuous_columns[index]}__missing"
            for index in getattr(self.imputer.indicator_, "features_", [])
        ]
        self.continuous_feature_names = self.raw_continuous_columns + indicator_names
        return self

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.raw_continuous_columns:
            raise RuntimeError("FeaturePreprocessor must be fit on training data first.")
        _validate_feature_schema(frame)
        raw = frame[self.raw_continuous_columns].apply(pd.to_numeric, errors="coerce")
        continuous = self.scaler.transform(self.imputer.transform(raw)).astype(np.float32)
        fingerprint = frame[FINGERPRINT_COLUMNS].to_numpy(dtype=np.float32, copy=True)
        if not np.isin(fingerprint, [0.0, 1.0]).all():
            raise ValueError("Morgan fingerprint contains values other than 0/1.")
        all_features = np.hstack([continuous, fingerprint]).astype(np.float32, copy=False)
        return all_features, fingerprint, continuous

    def fit_transform_splits(self, splits: FixedSplits) -> ModelMatrices:
        self.fit(splits.train)
        train_all, train_fp, train_cont = self.transform(splits.train)
        val_all, val_fp, val_cont = self.transform(splits.validation)
        test_all, test_fp, test_cont = self.transform(splits.test_features)
        return ModelMatrices(
            train_all=train_all,
            validation_all=val_all,
            test_all=test_all,
            train_fp=train_fp,
            validation_fp=val_fp,
            test_fp=test_fp,
            train_continuous=train_cont,
            validation_continuous=val_cont,
            test_continuous=test_cont,
            all_feature_names=self.continuous_feature_names + FINGERPRINT_COLUMNS,
            continuous_feature_names=self.continuous_feature_names,
        )


def _validate_feature_schema(frame: pd.DataFrame) -> None:
    required = set(DESCRIPTOR_COLUMNS + FINGERPRINT_COLUMNS)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required feature columns: {missing[:10]}")


def load_fixed_splits(project_root: Path) -> FixedSplits:
    split_root = project_root / "data" / "splits" / "experimental_dielectric"
    train = pd.read_parquet(split_root / "train.parquet")
    validation = pd.read_parquet(split_root / "validation.parquet")
    test_features = pd.read_parquet(split_root / "test_features.parquet")

    if TARGET_COLUMN not in train or TARGET_COLUMN not in validation:
        raise ValueError("Train and validation files must contain the target.")
    leaked = [
        column
        for column in test_features.columns
        if column.lower() in {"dielectric_constant", "actual_epsilon", "target", "y"}
    ]
    if leaked:
        raise ValueError(f"Held-out test feature file contains target-like columns: {leaked}")

    group_sets = [
        set(part["polymer_group_id"].astype(str))
        for part in (train, validation, test_features)
    ]
    if not (
        group_sets[0].isdisjoint(group_sets[1])
        and group_sets[0].isdisjoint(group_sets[2])
        and group_sets[1].isdisjoint(group_sets[2])
    ):
        raise ValueError("polymer_group_id leakage exists across fixed splits.")

    manifest = pd.read_csv(split_root / "split_manifest.csv")
    expected = {
        "train": set(train["record_id"]),
        "validation": set(validation["record_id"]),
        "test": set(test_features["record_id"]),
    }
    for split_name, record_ids in expected.items():
        manifest_ids = set(manifest.loc[manifest["split"].eq(split_name), "record_id"])
        if record_ids != manifest_ids:
            raise ValueError(f"{split_name} no longer matches split_manifest.csv")
    return FixedSplits(train=train, validation=validation, test_features=test_features)


def load_holdout_targets(project_root: Path, expected_record_ids: pd.Series) -> pd.DataFrame:
    """Load final labels only after model selection and checkpointing are complete."""
    path = (
        project_root
        / "data"
        / "holdout_answers"
        / "DO_NOT_USE_FOR_TRAINING_test_targets.csv"
    )
    answers = pd.read_csv(path)
    if set(answers["record_id"]) != set(expected_record_ids):
        raise ValueError("Holdout answer IDs do not exactly match fixed test features.")
    if answers[TARGET_COLUMN].isna().any():
        raise ValueError("Holdout answer key contains missing targets.")
    return answers
