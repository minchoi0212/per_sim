# Raw data policy

Files below this directory are unmodified snapshots from public repositories. Pipeline scripts read them but never edit or overwrite them. `scripts/download_public_datasets.py` skips any existing destination. `raw_manifest.csv` is regenerated with path, byte size, and SHA-256 digest so that source snapshots can be audited.

| Directory | Source | Acquisition |
| --- | --- | --- |
| `openpoly/` | WangGroupFDU/Openpoly_benchmark | Public GitHub |
| `opecm/` | yecaichao/OPECM-Dataset | Public GitHub |
| `other_public/happy/` | JNU-SML/HAPPY | Public GitHub |
| `other_public/hysonlab/` | HySonLab/Polymers | Public GitHub |
| `other_public/polymer_cif/` | Dryad dataset public GitHub mirror cited by the 2025 paper | Public GitHub mirror; Dryad metadata is CC0-1.0 |

Repositories without an explicit license are marked `Not verified` in `data/sources.csv`; public downloadability is not treated as permission to ignore usage conditions.
