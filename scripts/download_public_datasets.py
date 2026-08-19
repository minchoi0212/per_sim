#!/usr/bin/env python3
"""Download only explicitly public files, without overwriting existing raw data."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

DOWNLOADS = {
    "openpoly": {
        "base": "https://raw.githubusercontent.com/WangGroupFDU/Openpoly_benchmark/main/",
        "files": {
            "data/final_polymer_properties_fromliterature.csv": RAW / "openpoly" / "final_polymer_properties_fromliterature.csv",
            "data/final_polymer_property_counts_fromliterature.csv": RAW / "openpoly" / "final_polymer_property_counts_fromliterature.csv",
            "README.md": RAW / "openpoly" / "UPSTREAM_README.md",
            "LICENSE": RAW / "openpoly" / "LICENSE",
        },
    },
    "opecm": {
        "base": "https://raw.githubusercontent.com/yecaichao/OPECM-Dataset/main/",
        "files": {
            "1_raw_data.csv": RAW / "opecm" / "1_raw_data.csv",
            "2_PU_data.csv": RAW / "opecm" / "2_PU_data.csv",
            "3_Descriptors.csv": RAW / "opecm" / "3_Descriptors.csv",
            "OPECM_dataset.xlsx": RAW / "opecm" / "OPECM_dataset.xlsx",
            "README.md": RAW / "opecm" / "UPSTREAM_README.md",
        },
    },
    "happy": {
        "base": "https://raw.githubusercontent.com/JNU-SML/HAPPY/main/",
        "files": {
            "prediction/data/Experimental/csv/exp_train.csv": RAW / "other_public" / "happy" / "exp_train.csv",
            "prediction/data/Experimental/csv/exp_test.csv": RAW / "other_public" / "happy" / "exp_test.csv",
            "README.md": RAW / "other_public" / "happy" / "UPSTREAM_README.md",
        },
    },
    "hysonlab_soft_high_k": {
        "base": "https://raw.githubusercontent.com/HySonLab/Polymers/main/",
        "files": {
            "DE%20Data%20Collection.csv": RAW / "other_public" / "hysonlab" / "DE Data Collection.csv",
            "README.md": RAW / "other_public" / "hysonlab" / "UPSTREAM_README.md",
        },
    },
    "polymer_cif_github_mirror": {
        "base": "https://raw.githubusercontent.com/lamiccio/Polymer_CIFs/main/",
        "files": {
            "Polymer_CIF.zip": RAW / "other_public" / "polymer_cif" / "Polymer_CIF.zip",
        },
    },
}


def download(url: str, destination: Path, timeout: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "polymer-dielectric-dataset/0.1 (academic reproducibility)"},
    )
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".part", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                shutil.copyfileobj(response, temporary)
            temporary_path.replace(destination)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()
    failures = 0
    for source, specification in DOWNLOADS.items():
        for relative_url, destination in specification["files"].items():
            if destination.exists():
                print(f"[SKIPPED] {source}: already exists: {destination.relative_to(ROOT)}")
                continue
            url = f"{specification['base']}{relative_url}"
            try:
                download(url, destination, args.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                failures += 1
                print(f"[SKIPPED] {source} download failed: {url}: {exc}")
                continue
            print(f"[DOWNLOADED] {source}: {destination.relative_to(ROOT)}")
    print("[MANUAL] Frequency-dependent 738-polymer dataset requires an academic request.")
    print("[MANUAL] PoLyInfo bulk acquisition is not automated; follow its official terms.")
    return 0 if failures == 0 else 0  # Individual failures never abort the pipeline.


if __name__ == "__main__":
    sys.exit(main())
