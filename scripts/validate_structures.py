#!/usr/bin/env python3
"""Validate and canonicalize structures without repairing ambiguous input."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polymer_dielectric.structures import validate_structures  # noqa: E402


def main() -> None:
    source = ROOT / "data" / "interim" / "normalized_records.parquet"
    destination = ROOT / "data" / "interim" / "structure_validated.parquet"
    frame = pd.read_parquet(source)
    validated = validate_structures(frame)
    validated.to_parquet(destination, index=False)
    print(
        f"[WROTE] {destination}: {validated.shape}; "
        f"RDKit parsed={int(validated['structure_valid'].sum())}; "
        f"semantics accepted={int(validated['structure_semantics_valid'].sum())}"
    )


if __name__ == "__main__":
    main()
