# Polymer Dielectric Dataset Pipeline

> **Public repository note:** row-level datasets, test answers, per-record
> predictions, and trained checkpoints are intentionally excluded because some
> upstream sources did not state redistribution terms. See
> [PUBLIC_RELEASE.md](PUBLIC_RELEASE.md) for the exact included/excluded scope
> and local reproduction steps.

This repository builds a provenance-preserving polymer dielectric dataset from publicly downloadable files. It keeps experimental and computational targets separate, preserves missing measurement conditions as null, validates 1D structures conservatively with RDKit, and produces 9 RDKit descriptors plus a 1024-bit radius-2 Morgan fingerprint.

When acquired locally, `data/raw/` files are treated as immutable source
snapshots. Scripts never repair or overwrite them. They are ignored in this
public repository and can be regenerated with the download/build commands.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt

# Optional: downloads only missing public files; failures do not stop the build.
python scripts/download_public_datasets.py

python scripts/build_dataset.py
pytest -q
```

Equivalent explicit steps:

```bash
python scripts/normalize_datasets.py
python scripts/validate_structures.py
python scripts/generate_features.py
python scripts/create_data_splits.py
python scripts/generate_dataset_report.py
```

## Completed experiment snapshots

The public-safe aggregate snapshot of the original experiment is stored under
`experiments/initial_three_model_holdout_seed42/`. It preserves the verified
XGBoost/MLP/Hybrid MLP-KAN metrics and figures. The local research archive also
contains row-level predictions, checkpoints, and a SHA-256 manifest; those
items are not redistributed here.

## Extended validation experiment

The reliability, ablation, residual, group-CV, and structure-generalization
experiments are stored separately under
`experiments/extended_validation_seed42/`. Its own `README.md` maps every result,
figure, model, and split file and records the actual findings and limitations.
The sequential public notebook, with row-level outputs cleared, is
`notebooks/dielectric_prediction_extended.ipynb`.

Run the extended experiment with:

```bash
python scripts/run_extended_validation.py
python scripts/create_extended_notebook.py
```

## Fixed train/validation/test split

The model-comparison dataset is restricted to ML-eligible rows satisfying both
`experimental_or_computational == experimental` and
`dielectric_type == experimental_dielectric_constant`. Computed electronic,
ionic, and total targets are not mixed into this experiment.

`scripts/create_data_splits.py` creates a deterministic, group-aware 70/15/15
split with `RANDOM_STATE=42`. All rows sharing a `polymer_group_id` remain in
one partition.

- `data/splits/experimental_dielectric/train.parquet`: training features and labels
- `data/splits/experimental_dielectric/validation.parquet`: validation features and labels
- `data/splits/experimental_dielectric/test_features.parquet`: held-out test features, with no target column
- `data/splits/experimental_dielectric/split_manifest.csv`: immutable record-to-split assignment
- `data/splits/experimental_dielectric/split_summary.json`: counts and leakage checks
- `data/holdout_answers/DO_NOT_USE_FOR_TRAINING_test_targets.csv`: test answer key; use only once model settings are frozen

Do not open, merge, or inspect the answer-key target distribution during model
selection. Scaling is fit on `train.parquet` only. Validation is used for early
stopping; the held-out answer key is joined by `record_id` only for final metrics.

## Target safety

`dielectric_constant` is a shared numeric storage field, not an instruction to pool all rows. Always filter jointly on:

- `dielectric_type`
- `experimental_or_computational`
- measurement conditions required by the modeling question

Electronic, ionic, total, experimental, and condition-unknown dielectric targets are intentionally retained as different categories. No frequency or temperature is imputed. The current automatically acquired experimental sources do not provide machine-readable frequency or temperature metadata, so condition-dependent modeling requires the manual dataset described in `docs/manual_data_requests.md`.

## Structure policy

- RDKit `2025.03.6` is used for all descriptors and fingerprints.
- PSMILES dummy atoms (`*`/`[*]`) are preserved.
- No end caps are invented, no dummy atom is replaced, and no CIF-to-SMILES conversion is attempted.
- RDKit syntax parsing and conservative polymer semantics are separate flags.
- A PSMILES enters `ml_features.parquet` only when it has exactly two terminal dummy atoms in one connected component.
- Plain SMILES enters only as one connected component without dummy atoms.
- CIF-only rows remain useful in the computational master table but are excluded from 1D fingerprint features.

## Data Sources

### OpenPoly

- Dataset: OpenPoly
- Original authors: Ji-Feng Wang, Yu-Bo Sun, Qiu-Tong Chen, Fei-Fan Ji, Yuan-Yuan Song, Meng-Yuan Ruan, Ying Wang
- Paper title: *OpenPoly: A Polymer Database Empowering Benchmarking and Multi-property Predictions*
- DOI: `10.1007/s10118-025-3402-y`
- Official publication: https://doi.org/10.1007/s10118-025-3402-y
- Repository: https://github.com/WangGroupFDU/Openpoly_benchmark
- Raw records obtained: 741 polymer rows
- Dielectric-related source rows: 295
- Records retained after long-format expansion: 885 (electronic, ionic, total kept separate)
- Properties used: dielectric constant electronic, ionic, total
- Structure representation: PSMILES
- Accessed: 2026-08-19
- License / access conditions: MIT repository license
- Notes: The CSV has no row-level paper DOI, frequency, temperature, or calculation-method field. Component decomposition is treated as computational; the uncertainty is explicitly recorded in each row.

### OPECM

- Dataset: Organic Polymer Energy Conversion Materials (OPECM)
- Original authors: Xiumin Liu, Xinyue Zhang, Yabei Wu, Xuehai Ju, Caichao Ye, Wenqing Zhang
- Paper title: *OPECM: A comprehensive dataset for organic polymer energy conversion materials enabling data-driven interpretative analysis*
- DOI: `10.1103/tqfw-w29l`
- Official publication: https://doi.org/10.1103/tqfw-w29l
- Repository: https://github.com/yecaichao/OPECM-Dataset
- Raw records obtained: 3,225
- Dielectric-related records: 502
- Records retained after cleaning: 502
- Properties used: original `ε/F·m-1` field
- Structure representation: source SMILES
- Accessed: 2026-08-19
- License / access conditions: Not verified; repository contained no `LICENSE` file at access date
- Notes: The repository's raw CSV, polymer-unit CSV, descriptor CSV, and XLSX are preserved. Final descriptors are recalculated locally. The target header is preserved in notes; row-level method, unit clarification, frequency, temperature, and literature DOI are absent.

### HAPPY experimental dielectric data

- Dataset: HAPPY experimental train/test data
- Original authors: Janghoon Kim et al.
- Paper title: *Enhancing deep learning predictive models with HAPPY representation*
- DOI: `10.1038/s41524-024-01293-8`
- Official publication: https://doi.org/10.1038/s41524-024-01293-8
- Repository: https://github.com/JNU-SML/HAPPY
- Raw records obtained: 56 (45 train + 11 test)
- Dielectric-related records: 56
- Records retained after cleaning: determined by the generated report
- Properties used: `exp`
- Structure representation: source `S0` SMILES/monomer representation
- Accessed: 2026-08-19
- License / access conditions: Not verified; repository contained no `LICENSE` file at access date
- Notes: Frequency, temperature, and measurement method are not present in the public CSV.

### Soft high-k elastomer data collection

- Dataset: `DE Data Collection.csv`
- Original authors: Brijesh LNU, Viet Thanh Duy Nguyen, Chengyi Xu, Truong-Son Hy
- Paper title: *Multimodal Machine Learning for Soft High-k Elastomers under Data Scarcity*
- DOI: Not verified for the aggregate dataset; per-row paper DOI is extracted from its source URL where possible
- Repository: https://github.com/HySonLab/Polymers
- Raw records obtained: 35
- Dielectric-related records: 35
- Records retained after cleaning: determined by the generated report
- Properties used: dielectric constant
- Structure representation: mixed SMILES/PSMILES, including dot-separated multi-component records
- Accessed: 2026-08-19
- License / access conditions: Not verified; repository contained no `LICENSE` file at access date
- Notes: Original strings are never repaired. Ambiguous multi-component PSMILES can parse syntactically but fail the stricter ML eligibility check.

### Polymer-CIF / Dryad

- Dataset: *A polymer dataset for accelerated property prediction and design*
- Original authors: Huan D. Tran, Arun Mannodi-Kanakkithodi, Chiho Kim, Vinit Sharma, Ghanshyam Pilania, Rampi Ramprasad
- Dataset DOI: `10.5061/dryad.5ht3n`
- Paper DOI: `10.1038/sdata.2016.12`
- Official dataset: https://datadryad.org/dataset/doi:10.5061/dryad.5ht3n
- Public paper-linked mirror used: https://github.com/lamiccio/Polymer_CIFs
- Raw records obtained: 1,073 CIF files
- Records retained after long-format expansion: 3,219 (electronic, ionic, total)
- Properties used: computed dielectric constant electronic, ionic, total
- Structure representation: 3D CIF; no 1D structure inferred
- Accessed: 2026-08-19
- License / access conditions: CC0-1.0 on the Dryad record
- Notes: Official Dryad file endpoints returned HTTP 401/403 in this environment. The openly accessible mirror was used without bypassing access controls. CIF rows are excluded from Morgan features.

### PoLyInfo

- Database: PoLyInfo (NIMS)
- Official URL: https://polymer.nims.go.jp/en/
- Relevant properties: polymer structures and physical-property records, subject to service coverage and terms
- Automated collection: No
- Manual acquisition required: Yes
- Usage conditions: Official access and use conditions apply; no bulk scraping or restriction bypass was attempted

## Output layout

```text
data/
├── raw/                  # immutable source snapshots + SHA-256 manifest
├── manual/               # user-supplied, separately licensed data
├── interim/
│   ├── normalized_records.parquet
│   └── structure_validated.parquet
├── processed/
│   ├── polymer_dielectric_master.parquet
│   ├── polymer_dielectric_master.csv
│   ├── experimental_dataset.parquet
│   ├── computational_dataset.parquet
│   ├── ml_features.parquet
│   └── feature_groups.yaml
└── sources.csv
```

`polymer_group_id` is deterministic from canonical structure, or from source/polymer ID for CIF-only entries, and is suitable for `GroupShuffleSplit`/`GroupKFold`. `possible_duplicate` flags cross-source look-alikes while retaining their independent provenance.

## Three-model comparison

### What was reused from `screening_1st.ipynb`

The reference notebook loads `polymer_dielectric_starter_dataset_54.csv`, uses
`smiles` as the structure field and `dielectric_constant` as the target, and
computes these nine RDKit descriptors: `MolWt`, `TPSA`, `MolLogP`,
`NumHDonors`, `NumHAcceptors`, `NumRotatableBonds`, `RingCount`,
`HeavyAtomCount`, and `FractionCSP3`. It also computes a radius-2, 1024-bit
Morgan fingerprint and originally names its bits `fp_0` through `fp_1023`.
Its XGBoost settings are 300 trees, depth 4, learning rate 0.05, subsample 0.8,
and column subsample 0.8. These scientific definitions and hyperparameters are
preserved.

The integrated table uses `canonical_structure`, `LogP` (the value is still
RDKit `Descriptors.MolLogP`), and zero-padded `FP_0000` through `FP_1023` names.
The original row-wise 80/20 `train_test_split` was not reused because it had no
validation set and could place repeated observations of a polymer on both
sides. It was replaced by the already frozen, group-disjoint 389/83/84 split.
Ridge, Random Forest, cross-validation, full-data fitting, and candidate
screening cells remain reference analyses but are outside this three-model
comparison.

### Fixed data boundary

All models load exactly the existing files under
`data/splits/experimental_dielectric/`; the comparison code never resplits the
data. The experiment uses 389 train rows (387 groups), 83 validation rows, and
84 test rows. The target is experimental dielectric constant only. No
computational target is pooled. Current eligible rows contain no measured
frequency or temperature, so the continuous branch has nine inputs. The code
will include `log10_frequency_hz` and `temperature_k` only when train contains
observed values; it never fills an absent temperature with 298.15 K.

The `FeaturePreprocessor` is fit on train only. It median-imputes observed
continuous columns, adds explicit missingness indicators when needed, and then
standardizes them. Morgan bits remain unscaled binary values. Test labels are
not imported until every model and checkpoint has been saved. Run without
`--evaluate-holdout` during model development.

### Models

- **XGBoost:** 1033 inputs, `n_estimators=300`, `max_depth=4`,
  `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, gain
  importance, and validation early stopping. `n_jobs=1` avoids a macOS native
  OpenMP crash and makes the small experiment deterministic.
- **MLP:** `1033 → 128 → 32 → 1`, ReLU and dropout, AdamW, MSE loss,
  learning rate `1e-3`, weight decay `1e-4`, and validation early stopping.
- **Hybrid MLP-KAN:** Morgan `1024 → 64 → 16` MLP encoder plus continuous
  `9 → 8 → 3` efficient-KAN branch; concatenated `19 → 1` linear head.
  KAN uses grid size 5 and cubic splines (`spline_order=3`). Binary fingerprint
  bits are deliberately not passed through the spline branch.

The KAN implementation is
[Blealtan/efficient-kan](https://github.com/Blealtan/efficient-kan), MIT
licensed, package version 0.1.0, pinned to commit
`7b6ce1c87f18c8bc90c208f6b494042344216b11`. This implementation does not
provide pykan's learned-function plotting interface, so no potentially
misleading spline-function plot is manufactured. The XGBoost gain-importance
plot is provided instead.

### Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt

# Development run: train and select with validation; do not read test labels.
python scripts/run_model_comparison.py

# Final, one-time evaluation after architecture/hyperparameters are frozen.
python scripts/run_model_comparison.py --evaluate-holdout

pytest -q
```

`notebooks/dielectric_model_comparison.ipynb` is the sequential research
front-end. It defaults to displaying the frozen results without retraining or
reopening the holdout key.

### Verified result on the fixed holdout

| Model | RMSE | MAE | R² | Train time (CPU s) | Best epoch | Trainable parameters |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.6614 | 0.4801 | 0.6149 | 0.058 | 66 | N/A |
| MLP | 0.7624 | 0.5721 | 0.4883 | 0.294 | 51 | 136,513 |
| Hybrid MLP-KAN | 0.6750 | 0.4888 | 0.5990 | 1.200 | 168 | 67,620 |

These are single-split results from only 554 unique polymer groups and should
not be presented as proof of universal superiority. CUDA was unavailable in
the verification environment, so peak VRAM is `NaN`; on an RTX system the code
records the CUDA device name and peak allocated memory automatically.

### Model-comparison outputs

- `experiments/initial_three_model_holdout_seed42/results/`: public aggregate
  metrics, runtime metadata, configuration, and feature importance
- `experiments/initial_three_model_holdout_seed42/figures/`: public comparison,
  actual-vs-predicted, training-curve, and importance figures
- Local-only `results/test_predictions.csv`: provenance, actual values, and
  predictions; intentionally ignored by Git
- Local-only `models/`: XGBoost and PyTorch checkpoints; intentionally ignored
  by Git

### Leakage and data-quality findings

- The original notebook's 80/20 row split was a polymer-group leakage risk and
  had no untouched validation set.
- Its later cross-validation and full-data candidate model consume all rows, so
  those cells cannot provide a final unseen score.
- The integrated split has zero `polymer_group_id` overlap and hides every
  target-like field from `test_features.parquet`.
- Frequency, temperature, measurement method, and row-level literature DOI are
  missing for much of the public experimental data. No values were invented.
- Two observations share polymer groups within train; they remain together by
  design. Cross-source duplication and uncertain provenance should continue to
  be audited as manually licensed data are added.

## Known limitations

- Current ML-ready rows have no frequency or temperature metadata. This is a source-data limitation, not an imputation failure.
- Several repositories are publicly readable but do not state an explicit license; those records are marked `Not verified` and should not be redistributed beyond applicable terms without review.
- OpenPoly and Polymer-CIF may overlap upstream, but CIF entries lack a trusted 1D identifier mapping in these files. They are not merged by value alone.
- `MolWt` and other RDKit descriptors are repeat-unit graph descriptors for accepted PSMILES, not bulk-polymer molecular weights.
