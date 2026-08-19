# Polymer Dielectric Dataset Summary

Generated from the processed artifacts. Missing conditions remain missing; no default frequency or temperature was imputed.

## Core metrics

| Metric | Value |
| --- | --- |
| Total raw rows (source-native units) | 5130 |
| Normalized dielectric records | 4697 |
| Master rows after exact within-source deduplication | 4696 |
| Unique polymer groups | 1852 |
| Unique RDKit parse-valid canonical structures | 757 |
| Unique ML-eligible canonical structures | 744 |
| Experimental rows | 592 |
| Computational rows | 4104 |
| Unknown target-origin rows | 0 |
| Rows with dielectric target | 4696 |
| Rows with frequency | 0 |
| Rows with temperature | 0 |
| RDKit parse-valid rows | 1455 |
| Conservative structure-semantics-valid rows | 1441 |
| Rows without parse-valid 1D structure | 3241 |
| Possible cross-source duplicate rows | 0 |
| Exact within-source duplicates removed | 1 |
| Final ML/KAN-usable rows | 1441 |

## Source counts

| source_id | dataset_name | raw_record_count | dielectric_related_row_count | usable_record_count | master_rows |
| --- | --- | --- | --- | --- | --- |
| opecm | OPECM | 3225 | 502 | 502 | 502 |
| polymer_cif_dryad | A polymer dataset for accelerated property prediction and design | 1073 | 1073 | 3219 | 3219 |
| openpoly | OpenPoly | 741 | 295 | 885 | 885 |
| happy | HAPPY experimental dielectric dataset | 56 | 56 | 56 | 56 |
| hysonlab_soft_high_k | Soft high-k elastomer data collection | 35 | 35 | 35 | 34 |
| frequency_dependent_request | Frequency-dependent dielectric constant dataset | 0 | 0 | 0 | 0 |
| polyinfo_restricted | PoLyInfo | 0 | 0 | 0 | 0 |

## Dielectric target types

| dielectric_type | rows |
| --- | --- |
| electronic_dielectric_constant | 1368 |
| ionic_dielectric_constant | 1368 |
| total_dielectric_constant | 1368 |
| experimental_dielectric_constant | 592 |

## Source coverage

| source_id | rows | target | frequency | temperature | parse_valid | semantics_valid |
| --- | --- | --- | --- | --- | --- | --- |
| happy | 56 | 56 | 0 | 0 | 56 | 54 |
| hysonlab_soft_high_k | 34 | 34 | 0 | 0 | 12 | 3 |
| opecm | 502 | 502 | 0 | 0 | 502 | 499 |
| openpoly | 885 | 885 | 0 | 0 | 885 | 885 |
| polymer_cif_dryad | 3219 | 3219 | 0 | 0 | 0 | 0 |

## Dielectric constant distribution

| count | min | p25 | median | p75 | max |
| --- | --- | --- | --- | --- | --- |
| 4696 | 0.0 | 2.620375 | 3.48784 | 4.573798 | 194.0 |

## Frequency distribution (Hz)

No records.

## Temperature distribution (K)

No records.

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
