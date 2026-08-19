#!/usr/bin/env python3
"""Normalize source files into a provenance-preserving long table."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polymer_dielectric.adapters import ACCESS_DATE, load_all  # noqa: E402


def write_raw_manifest(raw_root: Path) -> None:
    rows = []
    for path in sorted(raw_root.rglob("*")):
        if not path.is_file() or path.name == "raw_manifest.csv":
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        rows.append(
            {
                "relative_path": str(path.relative_to(ROOT)),
                "size_bytes": path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        )
    pd.DataFrame(rows).to_csv(raw_root / "raw_manifest.csv", index=False)


def sources_table(counts: dict[str, dict[str, int]]) -> pd.DataFrame:
    def count(source: str, field: str) -> int:
        return int(counts.get(source, {}).get(field, 0))

    rows = [
        {
            "source_id": "openpoly",
            "dataset_name": "OpenPoly",
            "paper_title": "OpenPoly: A Polymer Database Empowering Benchmarking and Multi-property Predictions",
            "authors": "Ji-Feng Wang; Yu-Bo Sun; Qiu-Tong Chen; Fei-Fan Ji; Yuan-Yuan Song; Meng-Yuan Ruan; Ying Wang",
            "doi": "10.1007/s10118-025-3402-y",
            "url": "https://doi.org/10.1007/s10118-025-3402-y",
            "repository_url": "https://github.com/WangGroupFDU/Openpoly_benchmark",
            "license": "MIT (repository)",
            "access_date": ACCESS_DATE,
            "raw_file": "data/raw/openpoly/final_polymer_properties_fromliterature.csv",
            "raw_record_count": count("openpoly", "raw_rows"),
            "usable_record_count": count("openpoly", "normalized_records"),
            "notes": "295 polymers have all three computed dielectric components, expanded to 885 long-format records.",
        },
        {
            "source_id": "opecm",
            "dataset_name": "OPECM",
            "paper_title": "OPECM: A comprehensive dataset for organic polymer energy conversion materials enabling data-driven interpretative analysis",
            "authors": "Xiumin Liu; Xinyue Zhang; Yabei Wu; Xuehai Ju; Caichao Ye; Wenqing Zhang",
            "doi": "10.1103/tqfw-w29l",
            "url": "https://doi.org/10.1103/tqfw-w29l",
            "repository_url": "https://github.com/yecaichao/OPECM-Dataset",
            "license": "Not verified",
            "access_date": ACCESS_DATE,
            "raw_file": "data/raw/opecm/1_raw_data.csv",
            "raw_record_count": count("opecm", "raw_rows"),
            "usable_record_count": count("opecm", "normalized_records"),
            "notes": "502/3225 rows contain the dielectric target. Repository has no LICENSE file at access date.",
        },
        {
            "source_id": "happy",
            "dataset_name": "HAPPY experimental dielectric dataset",
            "paper_title": "Enhancing deep learning predictive models with HAPPY representation",
            "authors": "Janghoon Kim et al.",
            "doi": "10.1038/s41524-024-01293-8",
            "url": "https://doi.org/10.1038/s41524-024-01293-8",
            "repository_url": "https://github.com/JNU-SML/HAPPY",
            "license": "Not verified",
            "access_date": ACCESS_DATE,
            "raw_file": "data/raw/other_public/happy/exp_train.csv; data/raw/other_public/happy/exp_test.csv",
            "raw_record_count": count("happy", "raw_rows"),
            "usable_record_count": count("happy", "normalized_records"),
            "notes": "Public CSV contains 45 train and 11 test experimental records; conditions are not tabulated.",
        },
        {
            "source_id": "hysonlab_soft_high_k",
            "dataset_name": "Soft high-k elastomer data collection",
            "paper_title": "Multimodal Machine Learning for Soft High-k Elastomers under Data Scarcity",
            "authors": "Brijesh LNU; Viet Thanh Duy Nguyen; Chengyi Xu; Truong-Son Hy",
            "doi": "Not verified",
            "url": "https://github.com/HySonLab/Polymers",
            "repository_url": "https://github.com/HySonLab/Polymers",
            "license": "Not verified",
            "access_date": ACCESS_DATE,
            "raw_file": "data/raw/other_public/hysonlab/DE Data Collection.csv",
            "raw_record_count": count("hysonlab_soft_high_k", "raw_rows"),
            "usable_record_count": count("hysonlab_soft_high_k", "normalized_records"),
            "notes": "35 records with a per-row literature URL; repository has no LICENSE file at access date.",
        },
        {
            "source_id": "polymer_cif_dryad",
            "dataset_name": "A polymer dataset for accelerated property prediction and design",
            "paper_title": "A polymer dataset for accelerated property prediction and design",
            "authors": "Huan D. Tran; Arun Mannodi-Kanakkithodi; Chiho Kim; Vinit Sharma; Ghanshyam Pilania; Rampi Ramprasad",
            "doi": "10.5061/dryad.5ht3n",
            "url": "https://datadryad.org/dataset/doi:10.5061/dryad.5ht3n",
            "repository_url": "https://github.com/lamiccio/Polymer_CIFs",
            "license": "CC0-1.0",
            "access_date": ACCESS_DATE,
            "raw_file": "data/raw/other_public/polymer_cif/Polymer_CIF.zip",
            "raw_record_count": count("polymer_cif_dryad", "raw_rows"),
            "usable_record_count": count("polymer_cif_dryad", "normalized_records"),
            "notes": "1073 CIFs expanded to three computed dielectric components. No 1D structure was inferred; excluded from Morgan features.",
        },
        {
            "source_id": "frequency_dependent_request",
            "dataset_name": "Frequency-dependent dielectric constant dataset",
            "paper_title": "Frequency-dependent dielectric constant prediction of polymers using machine learning",
            "authors": "Lihua Chen; Chiho Kim; Rohit Batra; Jordan P. Lightstone; Chao Wu; Zongze Li; Ajinkya A. Deshmukh; Yifei Wang; Huan D. Tran; Priya Vashishta; Gregory A. Sotzing; Yang Cao; Rampi Ramprasad",
            "doi": "10.1038/s41524-020-0333-6",
            "url": "https://doi.org/10.1038/s41524-020-0333-6",
            "repository_url": "Not available",
            "license": "Academic use upon reasonable request",
            "access_date": ACCESS_DATE,
            "raw_file": "manual acquisition required",
            "raw_record_count": 0,
            "usable_record_count": 0,
            "notes": "Paper reports 1210 measurements for 738 unique polymers at nine frequencies; not auto-collected.",
        },
        {
            "source_id": "polyinfo_restricted",
            "dataset_name": "PoLyInfo",
            "paper_title": "Not applicable",
            "authors": "NIMS",
            "doi": "Not verified",
            "url": "https://polymer.nims.go.jp/en/",
            "repository_url": "Not available",
            "license": "Official access and usage conditions apply",
            "access_date": ACCESS_DATE,
            "raw_file": "manual acquisition required",
            "raw_record_count": 0,
            "usable_record_count": 0,
            "notes": "No automated bulk scraping or access-control bypass was attempted.",
        },
    ]
    frame = pd.DataFrame(rows)
    dielectric_counts = {
        source_id: int(source_counts.get("dielectric_rows", 0))
        for source_id, source_counts in counts.items()
    }
    frame.insert(
        frame.columns.get_loc("usable_record_count"),
        "dielectric_related_row_count",
        frame["source_id"].map(dielectric_counts).fillna(0).astype(int),
    )
    return frame


def main() -> None:
    raw_root = ROOT / "data" / "raw"
    interim = ROOT / "data" / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    normalized, counts = load_all(raw_root)
    normalized.to_parquet(interim / "normalized_records.parquet", index=False)
    sources_table(counts).to_csv(ROOT / "data" / "sources.csv", index=False)
    write_raw_manifest(raw_root)
    print(f"[WROTE] {interim / 'normalized_records.parquet'}: {normalized.shape}")


if __name__ == "__main__":
    main()
