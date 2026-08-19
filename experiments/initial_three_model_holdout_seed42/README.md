# Initial three-model holdout experiment

This public-safe snapshot preserves the aggregate results from the first fixed
holdout comparison without publishing row-level targets, structures,
predictions, or model checkpoints.

## Fixed split

- Train: 389 rows / 387 polymer groups
- Validation: 83 rows / 83 groups
- Test: 84 rows / 84 groups
- Cross-split `polymer_group_id` overlap: 0
- Random seed: 42

## Results

| Model | RMSE | MAE | R² | CPU time (s) | Best epoch | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.6614 | 0.4801 | 0.6149 | 0.058 | 66 | N/A |
| MLP | 0.7624 | 0.5721 | 0.4883 | 0.294 | 51 | 136,513 |
| Hybrid MLP-KAN | 0.6750 | 0.4888 | 0.5990 | 1.200 | 168 | 67,620 |

## Files

- `results/model_comparison.csv`: aggregate test metrics and compute metadata
- `results/training_metadata.json`: device, validation, epoch, and parameter data
- `results/experiment_config.json`: seed, feature definition, software versions,
  and hashes of the local fixed-split files
- `results/xgboost_feature_importance.csv`: all aggregate gain importances
- `figures/`: metric, actual-vs-predicted, training-curve, and importance plots

The local research snapshot also contains per-record predictions, split
manifests, checkpoints, and executed notebooks. Those files are intentionally
excluded from the public repository; see `../../PUBLIC_RELEASE.md`.
