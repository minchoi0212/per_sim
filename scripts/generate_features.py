#!/usr/bin/env python3
"""Generate consistent RDKit descriptors and 1024-bit Morgan fingerprints."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polymer_dielectric.features import generate_features, rdkit_version  # noqa: E402
from polymer_dielectric.schema import DESCRIPTOR_COLUMNS, FP_COLUMNS, MASTER_COLUMNS  # noqa: E402


def main() -> None:
    source = ROOT / "data" / "interim" / "structure_validated.parquet"
    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    validated = pd.read_parquet(source)
    master, ml = generate_features(validated)
    ordered_master = [column for column in MASTER_COLUMNS if column in master.columns]
    ordered_master += [column for column in DESCRIPTOR_COLUMNS if column in master.columns]
    ordered_master += [
        column for column in master.columns if column not in set(ordered_master)
    ]
    master = master[ordered_master]
    master.to_parquet(processed / "polymer_dielectric_master.parquet", index=False)
    master.to_csv(processed / "polymer_dielectric_master.csv", index=False)
    master.loc[master["experimental_or_computational"].eq("experimental")].to_parquet(
        processed / "experimental_dataset.parquet", index=False
    )
    master.loc[master["experimental_or_computational"].eq("computational")].to_parquet(
        processed / "computational_dataset.parquet", index=False
    )
    ml.to_parquet(processed / "ml_features.parquet", index=False)
    feature_groups = {
        "fingerprint": FP_COLUMNS,
        "continuous": DESCRIPTOR_COLUMNS,
        "conditions": ["log10_frequency_hz", "temperature_k"],
        "target": ["dielectric_constant"],
        "grouping": ["polymer_group_id"],
        "target_stratification": ["dielectric_type", "experimental_or_computational"],
        "settings": {
            "morgan_radius": 2,
            "morgan_n_bits": 1024,
            "rdkit_version": rdkit_version(),
        },
    }
    with (processed / "feature_groups.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(feature_groups, handle, sort_keys=False, allow_unicode=True)
    print(f"[WROTE] master={master.shape}; ml_features={ml.shape}; RDKit={rdkit_version()}")


if __name__ == "__main__":
    main()
