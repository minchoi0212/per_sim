# Public release scope

This repository publishes the reproducible code, scientific configuration,
aggregate metrics, thesis-ready figures, and notebooks for the polymer
dielectric-permittivity project.

## Included

- Dataset acquisition, normalization, structure-validation, feature, split,
  training, evaluation, reporting, and archive scripts
- Python source modules and automated tests
- Data-source metadata, licensing notes, and manual acquisition instructions
- Aggregate holdout, group-CV, ablation, structure-split, robustness, residual,
  statistical, and feature-importance summaries
- Publication figures and paper-table CSV files
- Notebooks with outputs cleared so no row-level source data is redistributed

## Intentionally excluded

- Downloaded raw files and locally generated interim/processed Parquet or CSV
  datasets
- Fixed split row manifests and the separate test answer key
- Per-record SMILES, actual targets, predictions, residuals, and failure tables
- Trained model checkpoints and serialized preprocessors
- Executed notebook outputs that display row-level records

Several upstream public repositories did not provide an explicit redistribution
license at the time of access. Excluding their row-level records is a
conservative public-release decision, not a claim that the data cannot be used
under their applicable terms. Review each source's current terms before sharing
locally acquired data.

## Reproduce locally

Install dependencies, download available public inputs, build the dataset, and
run the experiments:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt

python scripts/download_public_datasets.py
python scripts/build_dataset.py
python scripts/run_model_comparison.py
python scripts/run_extended_validation.py
pytest -q
```

The scripts regenerate all ignored data, model, prediction, split-manifest, and
checkpoint paths in the local checkout.
