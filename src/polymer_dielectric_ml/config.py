from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    random_state: int = 42
    batch_size: int = 64
    max_epochs: int = 300
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 30
    min_delta: float = 1e-6
    mlp_hidden_dims: tuple[int, ...] = (128, 32)
    fp_encoder_dims: tuple[int, ...] = (64, 16)
    kan_hidden_dims: tuple[int, ...] = (8, 3)
    kan_grid_size: int = 5
    kan_spline_order: int = 3
    xgb_n_estimators: int = 300
    xgb_max_depth: int = 4
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8
    xgb_n_jobs: int = 1
    run_repeated_experiments: bool = False
    repeated_seeds: tuple[int, ...] = (42, 123, 2026)
    random_forest_estimators: int = 300
    parameter_matched_mlp_dims: tuple[int, ...] = (65,)
    cv_folds: int = 5
    inner_validation_fraction: float = 0.15
    structure_similarity_threshold: float = 0.70

    def as_dict(self) -> dict:
        return asdict(self)
