#!/usr/bin/env python3
"""Create a fixed group-aware 70/15/15 experimental holdout split.

The test targets are intentionally stored separately from test features so that
model-development code cannot consume them accidentally.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
TARGET_COLUMN = "dielectric_constant"


def group_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    first = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=RANDOM_STATE)
    train_index, heldout_index = next(
        first.split(frame, groups=frame["polymer_group_id"])
    )
    train = frame.iloc[train_index].copy()
    heldout = frame.iloc[heldout_index].copy()

    second = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=RANDOM_STATE)
    validation_index, test_index = next(
        second.split(heldout, groups=heldout["polymer_group_id"])
    )
    validation = heldout.iloc[validation_index].copy()
    test = heldout.iloc[test_index].copy()
    return train, validation, test


def assert_no_group_overlap(
    train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame
) -> None:
    train_groups = set(train["polymer_group_id"])
    validation_groups = set(validation["polymer_group_id"])
    test_groups = set(test["polymer_group_id"])
    assert train_groups.isdisjoint(validation_groups)
    assert train_groups.isdisjoint(test_groups)
    assert validation_groups.isdisjoint(test_groups)


def main() -> None:
    ml_path = ROOT / "data" / "processed" / "ml_features.parquet"
    frame = pd.read_parquet(ml_path)
    selected = frame.loc[
        frame["experimental_or_computational"].eq("experimental")
        & frame["dielectric_type"].eq("experimental_dielectric_constant")
    ].copy()
    if selected.empty:
        raise RuntimeError("No ML-eligible experimental dielectric rows were found.")
    if selected[TARGET_COLUMN].isna().any():
        raise RuntimeError("Experimental split candidate contains a missing target.")

    train, validation, test = group_split(selected)
    assert_no_group_overlap(train, validation, test)

    split_root = ROOT / "data" / "splits" / "experimental_dielectric"
    answer_root = ROOT / "data" / "holdout_answers"
    split_root.mkdir(parents=True, exist_ok=True)
    answer_root.mkdir(parents=True, exist_ok=True)

    train = train.sort_values("record_id").reset_index(drop=True)
    validation = validation.sort_values("record_id").reset_index(drop=True)
    test = test.sort_values("record_id").reset_index(drop=True)
    test_features = test.drop(columns=[TARGET_COLUMN])
    test_labels = test[
        [
            "record_id",
            "polymer_id",
            "polymer_group_id",
            "source_id",
            "source_row_id",
            TARGET_COLUMN,
        ]
    ].copy()

    train.to_parquet(split_root / "train.parquet", index=False)
    validation.to_parquet(split_root / "validation.parquet", index=False)
    test_features.to_parquet(split_root / "test_features.parquet", index=False)
    test_labels.to_csv(
        answer_root / "DO_NOT_USE_FOR_TRAINING_test_targets.csv", index=False
    )

    manifest = pd.concat(
        [
            train[["record_id", "polymer_group_id"]].assign(split="train"),
            validation[["record_id", "polymer_group_id"]].assign(split="validation"),
            test[["record_id", "polymer_group_id"]].assign(split="test"),
        ],
        ignore_index=True,
    ).sort_values("record_id")
    manifest.to_csv(split_root / "split_manifest.csv", index=False)

    summary = {
        "random_state": RANDOM_STATE,
        "split_method": "two-stage GroupShuffleSplit",
        "target_scope": {
            "experimental_or_computational": "experimental",
            "dielectric_type": "experimental_dielectric_constant",
        },
        "total_rows": len(selected),
        "total_polymer_groups": int(selected["polymer_group_id"].nunique()),
        "train": {
            "rows": len(train),
            "polymer_groups": int(train["polymer_group_id"].nunique()),
            "fraction": len(train) / len(selected),
        },
        "validation": {
            "rows": len(validation),
            "polymer_groups": int(validation["polymer_group_id"].nunique()),
            "fraction": len(validation) / len(selected),
        },
        "test": {
            "rows": len(test),
            "polymer_groups": int(test["polymer_group_id"].nunique()),
            "fraction": len(test) / len(selected),
        },
        "group_overlap_count": 0,
        "test_target_in_feature_file": TARGET_COLUMN in test_features.columns,
        "answer_key": "data/holdout_answers/DO_NOT_USE_FOR_TRAINING_test_targets.csv",
    }
    (split_root / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[WROTE] fixed split under {split_root}")


if __name__ == "__main__":
    main()
