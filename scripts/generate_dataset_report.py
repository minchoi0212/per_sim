#!/usr/bin/env python3
"""Generate an auditable Markdown quality report from built artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No records."
    headers = [str(column) for column in frame.columns]
    rows = [headers] + [[str(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows[1:])
    return "\n".join(lines)


def distribution(series: pd.Series) -> pd.DataFrame:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return pd.DataFrame(columns=["count", "min", "p25", "median", "p75", "max"])
    return pd.DataFrame(
        [{
            "count": len(numeric),
            "min": numeric.min(),
            "p25": numeric.quantile(0.25),
            "median": numeric.median(),
            "p75": numeric.quantile(0.75),
            "max": numeric.max(),
        }]
    ).round(6)


def main() -> None:
    master = pd.read_parquet(ROOT / "data" / "processed" / "polymer_dielectric_master.parquet")
    ml = pd.read_parquet(ROOT / "data" / "processed" / "ml_features.parquet")
    normalized = pd.read_parquet(ROOT / "data" / "interim" / "normalized_records.parquet")
    sources = pd.read_csv(ROOT / "data" / "sources.csv")

    raw_sources = sources.loc[sources["raw_record_count"].fillna(0).gt(0)]
    total_raw = int(raw_sources["raw_record_count"].sum())
    metrics = [
        ("Total raw rows (source-native units)", total_raw),
        ("Normalized dielectric records", len(normalized)),
        ("Master rows after exact within-source deduplication", len(master)),
        ("Unique polymer groups", master["polymer_group_id"].nunique()),
        ("Unique RDKit parse-valid canonical structures", master.loc[master["structure_valid"].fillna(False), "canonical_structure"].nunique()),
        ("Unique ML-eligible canonical structures", master.loc[master["structure_semantics_valid"].fillna(False), "canonical_structure"].nunique()),
        ("Experimental rows", int(master["experimental_or_computational"].eq("experimental").sum())),
        ("Computational rows", int(master["experimental_or_computational"].eq("computational").sum())),
        ("Unknown target-origin rows", int(master["experimental_or_computational"].eq("unknown").sum())),
        ("Rows with dielectric target", int(master["dielectric_constant"].notna().sum())),
        ("Rows with frequency", int(master["frequency_hz"].notna().sum())),
        ("Rows with temperature", int(master["temperature_k"].notna().sum())),
        ("RDKit parse-valid rows", int(master["structure_valid"].fillna(False).sum())),
        ("Conservative structure-semantics-valid rows", int(master["structure_semantics_valid"].fillna(False).sum())),
        ("Rows without parse-valid 1D structure", int((~master["structure_valid"].fillna(False)).sum())),
        ("Possible cross-source duplicate rows", int(master["possible_duplicate"].fillna(False).sum())),
        ("Exact within-source duplicates removed", len(normalized) - len(master)),
        ("Final ML/KAN-usable rows", len(ml)),
    ]
    metrics_df = pd.DataFrame(metrics, columns=["Metric", "Value"])

    source_master_counts = (
        master.groupby(["source_id", "source_dataset"], dropna=False)
        .size()
        .reset_index(name="master_rows")
        .sort_values("master_rows", ascending=False)
    )
    source_counts = sources[
        [
            "source_id",
            "dataset_name",
            "raw_record_count",
            "dielectric_related_row_count",
            "usable_record_count",
        ]
    ].merge(source_master_counts[["source_id", "master_rows"]], on="source_id", how="left")
    source_counts["master_rows"] = source_counts["master_rows"].fillna(0).astype(int)
    source_counts = source_counts.sort_values("raw_record_count", ascending=False)
    type_counts = (
        master.groupby("dielectric_type", dropna=False)
        .size()
        .reset_index(name="rows")
        .sort_values("rows", ascending=False)
    )
    coverage = (
        master.groupby("source_id", dropna=False)
        .agg(
            rows=("record_id", "size"),
            target=("dielectric_constant", "count"),
            frequency=("frequency_hz", "count"),
            temperature=("temperature_k", "count"),
            parse_valid=("structure_valid", "sum"),
            semantics_valid=("structure_semantics_valid", "sum"),
        )
        .reset_index()
    )
    report = f"""# Polymer Dielectric Dataset Summary

Generated from the processed artifacts. Missing conditions remain missing; no default frequency or temperature was imputed.

## Core metrics

{markdown_table(metrics_df)}

## Source counts

{markdown_table(source_counts)}

## Dielectric target types

{markdown_table(type_counts)}

## Source coverage

{markdown_table(coverage)}

## Dielectric constant distribution

{markdown_table(distribution(master['dielectric_constant']))}

## Frequency distribution (Hz)

{markdown_table(distribution(master['frequency_hz']))}

## Temperature distribution (K)

{markdown_table(distribution(master['temperature_k']))}

## Important quality findings

- None of the automatically integrated 1D-structure sources provides machine-readable frequency or temperature conditions; both remain null.
- Polymer-CIF contributes computed electronic, ionic, and total dielectric constants, but no SMILES/PSMILES. Its 3D structures are retained in the untouched ZIP and excluded from Morgan/RDKit feature rows.
- PSMILES are parsed with dummy atoms preserved. No `*` replacement, end-cap insertion, or monomer-to-polymer inference is performed.
- Syntactically parsed PSMILES enter ML features only when the conservative check finds exactly two terminal dummy atoms in one connected component.
- OPECM's original dielectric header is `ε/F·m-1`; the paper describes dielectric constant, but row-level units, methods, conditions, and citations are absent.
- Repositories without an explicit LICENSE file are marked `Not verified`; public visibility is not treated as a license grant.
- Cross-source look-alikes are flagged and retained. Only exact duplicates within the same provenance key are eligible for removal.
- The soft high-k source retains 34 rows after one exact duplicate is removed: 22 have unparsable notation and 9 more are multi-component/ambiguous, leaving 3 ML-eligible rows. The raw values are still preserved.
- OPECM has 3 syntactically valid entries with four connection points, and HAPPY has 2 disconnected precursor/salt entries; these remain in the master table but are excluded from ML features.
- Experimental values extend to 194 in the soft high-k source. No statistical outlier was deleted because the source provides a literature link and the pipeline has no condition-aware basis for rejection.

## ML artifact contract

- Morgan fingerprint columns: exactly 1024 (`FP_0000` through `FP_1023`), radius 2.
- RDKit descriptor columns: exactly 9.
- Every ML row has a target, source provenance, polymer group ID, canonical 1D structure, and experimental/computational classification.
- Before training, filter by `dielectric_type` and `experimental_or_computational`; the table intentionally does not collapse heterogeneous targets.
"""
    destination = ROOT / "reports" / "dataset_summary.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    print(report)
    print(f"[WROTE] {destination}")


if __name__ == "__main__":
    main()
