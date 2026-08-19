"""Source-specific, loss-minimizing normalization adapters."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pandas as pd

from .common import as_number, stable_id


ACCESS_DATE = "2026-08-19"


def _base_record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "record_id": pd.NA,
        "polymer_id": pd.NA,
        "polymer_name": pd.NA,
        "smiles_raw": pd.NA,
        "psmiles_raw": pd.NA,
        "canonical_structure": pd.NA,
        "dielectric_constant": pd.NA,
        "frequency_hz": pd.NA,
        "log10_frequency_hz": pd.NA,
        "frequency_raw": pd.NA,
        "frequency_unit_raw": pd.NA,
        "temperature_k": pd.NA,
        "temperature_raw": pd.NA,
        "temperature_unit_raw": pd.NA,
        "dielectric_type": "unknown",
        "measurement_type": pd.NA,
        "measurement_method": pd.NA,
        "experimental_or_computational": "unknown",
        "source_id": pd.NA,
        "source_dataset": pd.NA,
        "source_title": pd.NA,
        "source_authors": pd.NA,
        "source_doi": pd.NA,
        "source_url": pd.NA,
        "source_file": pd.NA,
        "source_row_id": pd.NA,
        "license": "Not verified",
        "access_notes": pd.NA,
        "notes": pd.NA,
    }
    record.update(overrides)
    return record


def load_openpoly(path: Path) -> tuple[list[dict[str, object]], int, int]:
    df = pd.read_csv(path)
    property_map = {
        "Dielectric Constant Electronic": "electronic_dielectric_constant",
        "Dielectric Constant Ionic": "ionic_dielectric_constant",
        "Dielectric Constant Total": "total_dielectric_constant",
    }
    records: list[dict[str, object]] = []
    dielectric_rows = int(df[list(property_map)].notna().any(axis=1).sum())
    for row_index, row in df.iterrows():
        for source_column, dielectric_type in property_map.items():
            value = as_number(row[source_column])
            if value is None:
                continue
            source_row_id = str(row_index + 2)
            record = _base_record(
                polymer_id=str(row["Name"]),
                polymer_name=str(row["Name"]),
                psmiles_raw=str(row["PSMILES"]),
                dielectric_constant=value,
                dielectric_type=dielectric_type,
                measurement_type="computational",
                measurement_method=(
                    "Electronic/ionic decomposition is characteristic of first-principles "
                    "dielectric calculations; row-level method is absent from the OpenPoly CSV."
                ),
                experimental_or_computational="computational",
                source_id="openpoly",
                source_dataset="OpenPoly",
                source_title="OpenPoly: A Polymer Database Empowering Benchmarking and Multi-property Predictions",
                source_authors="Ji-Feng Wang; Yu-Bo Sun; Qiu-Tong Chen; Fei-Fan Ji; Yuan-Yuan Song; Meng-Yuan Ruan; Ying Wang",
                source_doi="10.1007/s10118-025-3402-y",
                source_url="https://github.com/WangGroupFDU/Openpoly_benchmark",
                source_file="data/raw/openpoly/final_polymer_properties_fromliterature.csv",
                source_row_id=source_row_id,
                license="MIT (repository)",
                access_notes=f"Public GitHub repository; accessed {ACCESS_DATE}.",
                notes=(
                    f"Original column: {source_column}. OpenPoly retains three separate dielectric "
                    "components. No frequency, temperature, or row-level reference is present in the CSV."
                ),
            )
            record["record_id"] = stable_id(
                "rec", "openpoly", source_row_id, dielectric_type
            )
            records.append(record)
    return records, len(df), dielectric_rows


def load_opecm(path: Path) -> tuple[list[dict[str, object]], int, int]:
    df = pd.read_csv(path)
    target = "ε/F·m-1"
    records: list[dict[str, object]] = []
    subset = df[df[target].notna()]
    for row_index, row in subset.iterrows():
        source_row_id = str(row_index + 2)
        polymer_id = f"OPECM-{int(row['No.'])}"
        raw_structure = str(row["SMILES"])
        is_psmiles = "*" in raw_structure
        record = _base_record(
            polymer_id=polymer_id,
            polymer_name=pd.NA,
            smiles_raw=pd.NA if is_psmiles else raw_structure,
            psmiles_raw=raw_structure if is_psmiles else pd.NA,
            dielectric_constant=as_number(row[target]),
            dielectric_type="experimental_dielectric_constant",
            measurement_type="experimental",
            measurement_method=pd.NA,
            experimental_or_computational="experimental",
            source_id="opecm",
            source_dataset="OPECM",
            source_title="OPECM: A comprehensive dataset for organic polymer energy conversion materials enabling data-driven interpretative analysis",
            source_authors="Xiumin Liu; Xinyue Zhang; Yabei Wu; Xuehai Ju; Caichao Ye; Wenqing Zhang",
            source_doi="10.1103/tqfw-w29l",
            source_url="https://github.com/yecaichao/OPECM-Dataset",
            source_file="data/raw/opecm/1_raw_data.csv",
            source_row_id=source_row_id,
            license="Not verified (no LICENSE file in repository at access date)",
            access_notes=f"Public GitHub repository; accessed {ACCESS_DATE}.",
            notes=(
                "Original target column is 'ε/F·m-1'. The paper describes experimental benchmarks, "
                "but the CSV supplies neither frequency, temperature, method, nor row-level literature DOI. "
                "The original header is preserved here rather than interpreted as a physical unit."
            ),
        )
        record["record_id"] = stable_id("rec", "opecm", source_row_id, target)
        records.append(record)
    return records, len(df), len(subset)


def load_happy(paths: list[Path]) -> tuple[list[dict[str, object]], int, int]:
    records: list[dict[str, object]] = []
    raw_count = 0
    for path in paths:
        df = pd.read_csv(path)
        raw_count += len(df)
        for row_index, row in df.iterrows():
            source_row_id = f"{path.name}:{row_index + 2}"
            polymer_name = str(row["Unnamed: 0"])
            raw_structure = str(row["S0"])
            is_psmiles = "*" in raw_structure
            record = _base_record(
                polymer_id=polymer_name,
                polymer_name=polymer_name,
                smiles_raw=pd.NA if is_psmiles else raw_structure,
                psmiles_raw=raw_structure if is_psmiles else pd.NA,
                dielectric_constant=as_number(row["exp"]),
                dielectric_type="experimental_dielectric_constant",
                measurement_type="experimental",
                experimental_or_computational="experimental",
                source_id="happy",
                source_dataset="HAPPY experimental dielectric dataset",
                source_title="Enhancing deep learning predictive models with HAPPY representation",
                source_authors="Janghoon Kim et al.",
                source_doi="10.1038/s41524-024-01293-8",
                source_url="https://github.com/JNU-SML/HAPPY",
                source_file=f"data/raw/other_public/happy/{path.name}",
                source_row_id=source_row_id,
                license="Not verified (no LICENSE file in repository at access date)",
                access_notes=f"Public GitHub repository; accessed {ACCESS_DATE}.",
                notes=(
                    "Original fields: S0 structure and exp target. Frequency, temperature, and "
                    "measurement method are not present in the public CSV."
                ),
            )
            record["record_id"] = stable_id("rec", "happy", source_row_id, "exp")
            records.append(record)
    return records, raw_count, len(records)


_DOI_RE = re.compile(r"(?:doi(?:\.org)?/)(10\.\d{4,9}/[^\s?#]+)", re.IGNORECASE)


def _doi_from_url(url: str) -> object:
    match = _DOI_RE.search(url)
    return match.group(1).rstrip("/.,;") if match else pd.NA


def load_hyson(path: Path) -> tuple[list[dict[str, object]], int, int]:
    df = pd.read_csv(path)
    records: list[dict[str, object]] = []
    for row_index, row in df.iterrows():
        raw_structure = str(row["SMILE"]).strip()
        source_row_id = str(row_index + 2)
        url = str(row["Links"]).strip()
        is_psmiles = "*" in raw_structure
        record = _base_record(
            polymer_id=f"HYSON-{row_index + 1:03d}",
            smiles_raw=pd.NA if is_psmiles else raw_structure,
            psmiles_raw=raw_structure if is_psmiles else pd.NA,
            dielectric_constant=as_number(row["Dielectric Constant"]),
            dielectric_type="experimental_dielectric_constant",
            measurement_type="experimental",
            experimental_or_computational="experimental",
            source_id="hysonlab_soft_high_k",
            source_dataset="Soft high-k elastomer data collection",
            source_title="Multimodal Machine Learning for Soft High-k Elastomers under Data Scarcity",
            source_authors="Brijesh LNU; Viet Thanh Duy Nguyen; Chengyi Xu; Truong-Son Hy",
            source_doi=_doi_from_url(url),
            source_url=url,
            source_file="data/raw/other_public/hysonlab/DE Data Collection.csv",
            source_row_id=source_row_id,
            license="Not verified (no LICENSE file in repository at access date)",
            access_notes=f"Public GitHub repository; accessed {ACCESS_DATE}.",
            notes=(
                "The repository supplies a literature link per row. Frequency, temperature, and "
                "measurement method are not tabulated. Structures are preserved exactly, including "
                "dot-separated multi-component entries."
            ),
        )
        record["record_id"] = stable_id(
            "rec", "hysonlab_soft_high_k", source_row_id, "dielectric"
        )
        records.append(record)
    return records, len(df), len(records)


def _cif_metadata(text: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for line in text.splitlines():
        if not line.startswith("#") or ":" not in line:
            continue
        key, value = line[1:].split(":", 1)
        metadata[key.strip()] = value.strip()
    return metadata


def load_polymer_cif(path: Path) -> tuple[list[dict[str, object]], int, int]:
    property_map = {
        "Dielectric constant, electronic": "electronic_dielectric_constant",
        "Dielectric constant, ionic": "ionic_dielectric_constant",
        "Dielectric constant, total": "total_dielectric_constant",
    }
    records: list[dict[str, object]] = []
    with zipfile.ZipFile(path) as archive:
        names = sorted(name for name in archive.namelist() if name.lower().endswith(".cif"))
        for name in names:
            metadata = _cif_metadata(archive.read(name).decode("utf-8", errors="replace"))
            cif_id = Path(name).stem
            label = metadata.get("Label") or pd.NA
            for source_property, dielectric_type in property_map.items():
                value = as_number(metadata.get(source_property))
                if value is None:
                    continue
                record = _base_record(
                    polymer_id=f"POLYMER-CIF-{cif_id}",
                    polymer_name=label,
                    dielectric_constant=value,
                    dielectric_type=dielectric_type,
                    measurement_type="computational",
                    measurement_method="First-principles DFT/DFPT; detailed settings are documented in the associated Scientific Data paper.",
                    experimental_or_computational="computational",
                    source_id="polymer_cif_dryad",
                    source_dataset="A polymer dataset for accelerated property prediction and design",
                    source_title="A polymer dataset for accelerated property prediction and design",
                    source_authors="Huan D. Tran; Arun Mannodi-Kanakkithodi; Chiho Kim; Vinit Sharma; Ghanshyam Pilania; Rampi Ramprasad",
                    source_doi="10.5061/dryad.5ht3n",
                    source_url="https://datadryad.org/dataset/doi:10.5061/dryad.5ht3n",
                    source_file=f"data/raw/other_public/polymer_cif/Polymer_CIF.zip::{name}",
                    source_row_id=cif_id,
                    license="CC0-1.0 (Dryad record)",
                    access_notes=(
                        f"Official Dryad file endpoint returned HTTP 401/403 in this environment. "
                        f"The public paper-linked GitHub mirror was used; accessed {ACCESS_DATE}."
                    ),
                    notes=(
                        f"Original CIF property: {source_property}; CIF Source: "
                        f"{metadata.get('Source', 'Not provided')}; Class: "
                        f"{metadata.get('Class', 'Not provided')}. No SMILES/PSMILES is supplied; "
                        "the 3D CIF was not converted to a 1D structure."
                    ),
                )
                record["record_id"] = stable_id(
                    "rec", "polymer_cif_dryad", cif_id, dielectric_type
                )
                records.append(record)
    return records, len(names), len(names)


def load_all(raw_root: Path) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    records: list[dict[str, object]] = []
    counts: dict[str, dict[str, int]] = {}
    loaders = [
        (
            "openpoly",
            load_openpoly,
            (raw_root / "openpoly" / "final_polymer_properties_fromliterature.csv",),
        ),
        ("opecm", load_opecm, (raw_root / "opecm" / "1_raw_data.csv",)),
        (
            "happy",
            load_happy,
            ([
                raw_root / "other_public" / "happy" / "exp_train.csv",
                raw_root / "other_public" / "happy" / "exp_test.csv",
            ],),
        ),
        (
            "hysonlab_soft_high_k",
            load_hyson,
            (raw_root / "other_public" / "hysonlab" / "DE Data Collection.csv",),
        ),
        (
            "polymer_cif_dryad",
            load_polymer_cif,
            (raw_root / "other_public" / "polymer_cif" / "Polymer_CIF.zip",),
        ),
    ]
    for source_id, loader, args in loaders:
        missing = [str(path) for arg in args for path in (arg if isinstance(arg, list) else [arg]) if not Path(path).exists()]
        if missing:
            print(f"[SKIPPED] {source_id}: missing raw file(s): {', '.join(missing)}")
            counts[source_id] = {"raw_rows": 0, "dielectric_rows": 0, "normalized_records": 0}
            continue
        source_records, raw_rows, dielectric_rows = loader(*args)
        records.extend(source_records)
        counts[source_id] = {
            "raw_rows": int(raw_rows),
            "dielectric_rows": int(dielectric_rows),
            "normalized_records": len(source_records),
        }
        print(
            f"[OK] {source_id}: raw={raw_rows}, dielectric_rows={dielectric_rows}, "
            f"normalized_records={len(source_records)}"
        )
    return pd.DataFrame.from_records(records), counts
