#!/usr/bin/env python3
"""Run the complete local build from immutable raw files."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    "normalize_datasets.py",
    "validate_structures.py",
    "generate_features.py",
    "create_data_splits.py",
    "generate_dataset_report.py",
]


def main() -> None:
    for step in STEPS:
        command = [sys.executable, str(ROOT / "scripts" / step)]
        print(f"[RUN] {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
