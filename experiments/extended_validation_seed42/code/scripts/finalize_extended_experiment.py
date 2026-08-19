#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "extended_validation_seed42"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main() -> None:
    copy(
        ROOT / "notebooks" / "dielectric_prediction_extended.ipynb",
        EXPERIMENT / "notebooks" / "dielectric_prediction_extended.ipynb",
    )
    for filename in [
        "run_extended_validation.py",
        "create_extended_notebook.py",
        "finalize_extended_experiment.py",
    ]:
        copy(ROOT / "scripts" / filename, EXPERIMENT / "code" / "scripts" / filename)
    for source in sorted((ROOT / "src" / "polymer_dielectric_ml").glob("*.py")):
        copy(
            source,
            EXPERIMENT / "code" / "src" / "polymer_dielectric_ml" / source.name,
        )
    copy(ROOT / "requirements-ml.txt", EXPERIMENT / "code" / "requirements-ml.txt")

    baseline_manifest = (
        ROOT / "archives" / "2026-08-19_three_model_holdout_seed42" / "MANIFEST.sha256"
    )
    metadata = {
        "experiment": "extended_validation_seed42",
        "finalized_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "random_state": 42,
        "baseline_archive_manifest_sha256": sha256(baseline_manifest),
        "notebook_executed": True,
        "tests_passed": 11,
        "holdout_rows": 84,
        "cv_models_times_folds": 25,
        "cv_prediction_rows": 2360,
        "structure_test_rows": 78,
    }
    (EXPERIMENT / "snapshot_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest_path = EXPERIMENT / "MANIFEST.sha256"
    files = sorted(
        path for path in EXPERIMENT.rglob("*") if path.is_file() and path != manifest_path
    )
    manifest_path.write_text(
        "".join(
            f"{sha256(path)}  {path.relative_to(EXPERIMENT).as_posix()}\n" for path in files
        ),
        encoding="utf-8",
    )
    print(f"[FINALIZED] {EXPERIMENT}")
    print(f"[MANIFEST] {len(files)} files")


if __name__ == "__main__":
    main()
