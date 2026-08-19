#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost
from xgboost import XGBRegressor

from polymer_dielectric_ml.config import ExperimentConfig
from polymer_dielectric_ml.data_utils import (
    DESCRIPTOR_COLUMNS,
    FINGERPRINT_COLUMNS,
    FeaturePreprocessor,
    load_fixed_splits,
    load_holdout_targets,
)
from polymer_dielectric_ml.evaluation import (
    regression_metrics,
    save_actual_vs_predicted,
    save_metric_bars,
    save_training_curve,
    save_xgboost_importance,
)
from polymer_dielectric_ml.models import HybridMLPKAN, MLPRegressor, count_trainable_parameters
from polymer_dielectric_ml.train import predict_torch_model, set_global_seed, train_torch_model


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare XGBoost, MLP, and Hybrid MLP-KAN.")
    parser.add_argument(
        "--evaluate-holdout",
        action="store_true",
        help="Load the separately stored test labels after all models are frozen.",
    )
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(max_epochs=args.max_epochs, patience=args.patience)
    set_global_seed(config.random_state)

    results_root = ROOT / "results"
    figures_root = results_root / "figures"
    models_root = ROOT / "models"
    results_root.mkdir(exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)
    models_root.mkdir(exist_ok=True)

    splits = load_fixed_splits(ROOT)
    unique_polymers = sum(
        part["polymer_group_id"].nunique()
        for part in (splits.train, splits.validation, splits.test_features)
    )
    if unique_polymers < 1000:
        print(
            "WARNING: The current dataset contains only "
            f"{unique_polymers} unique split-level polymer groups. Neural-network and KAN "
            "results may have high variance; interpret test performance cautiously."
        )

    preprocessor = FeaturePreprocessor()
    matrices = preprocessor.fit_transform_splits(splits)
    joblib.dump(preprocessor, models_root / "feature_preprocessor.joblib")
    y_train = splits.train["dielectric_constant"].to_numpy(dtype=np.float32)
    y_validation = splits.validation["dielectric_constant"].to_numpy(dtype=np.float32)

    metadata = {
        "config": config.as_dict(),
        "split_rows": {
            "train": len(splits.train),
            "validation": len(splits.validation),
            "test": len(splits.test_features),
        },
        "feature_definition": {
            "descriptors": DESCRIPTOR_COLUMNS,
            "continuous_features_used": matrices.continuous_feature_names,
            "morgan_radius": 2,
            "morgan_bits": len(FINGERPRINT_COLUMNS),
            "all_model_input_features": len(matrices.all_feature_names),
        },
        "fixed_split_hashes": {
            name: sha256(ROOT / "data" / "splits" / "experimental_dielectric" / name)
            for name in [
                "train.parquet",
                "validation.parquet",
                "test_features.parquet",
                "split_manifest.csv",
            ]
        },
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "xgboost": xgboost.__version__,
            "efficient_kan": "0.1.0 @ commit 7b6ce1c87f18c8bc90c208f6b494042344216b11",
        },
    }
    (results_root / "experiment_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    xgb_model = XGBRegressor(
        n_estimators=config.xgb_n_estimators,
        max_depth=config.xgb_max_depth,
        learning_rate=config.xgb_learning_rate,
        subsample=config.xgb_subsample,
        colsample_bytree=config.xgb_colsample_bytree,
        random_state=config.random_state,
        n_jobs=config.xgb_n_jobs,
        objective="reg:squarederror",
        eval_metric="rmse",
        importance_type="gain",
        early_stopping_rounds=config.patience,
    )
    started = time.perf_counter()
    xgb_model.fit(
        matrices.train_all,
        y_train,
        eval_set=[(matrices.validation_all, y_validation)],
        verbose=False,
    )
    xgb_time = time.perf_counter() - started
    xgb_model.save_model(models_root / "xgboost_model.json")

    mlp_model = MLPRegressor(len(matrices.all_feature_names), config.mlp_hidden_dims)
    mlp_parameters = count_trainable_parameters(mlp_model)
    mlp_training = train_torch_model(
        mlp_model,
        (matrices.train_all,),
        y_train,
        (matrices.validation_all,),
        y_validation,
        models_root / "mlp_best.pt",
        batch_size=config.batch_size,
        max_epochs=config.max_epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        patience=config.patience,
        min_delta=config.min_delta,
        random_state=config.random_state,
    )

    hybrid_model = HybridMLPKAN(
        fingerprint_dim=len(FINGERPRINT_COLUMNS),
        continuous_dim=len(matrices.continuous_feature_names),
        fp_encoder_dims=config.fp_encoder_dims,
        kan_hidden_dims=config.kan_hidden_dims,
        grid_size=config.kan_grid_size,
        spline_order=config.kan_spline_order,
    )
    hybrid_parameters = count_trainable_parameters(hybrid_model)
    hybrid_training = train_torch_model(
        hybrid_model,
        (matrices.train_fp, matrices.train_continuous),
        y_train,
        (matrices.validation_fp, matrices.validation_continuous),
        y_validation,
        models_root / "hybrid_kan_best.pt",
        batch_size=config.batch_size,
        max_epochs=config.max_epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        patience=config.patience,
        min_delta=config.min_delta,
        random_state=config.random_state,
    )

    save_training_curve(
        mlp_training.history, figures_root / "mlp_training_curve.png", "MLP training curve"
    )
    save_training_curve(
        hybrid_training.history,
        figures_root / "hybrid_kan_training_curve.png",
        "Hybrid MLP-KAN training curve",
    )
    xgb_importance = save_xgboost_importance(
        xgb_model,
        matrices.all_feature_names,
        figures_root / "xgboost_feature_importance.png",
    )
    xgb_importance.to_csv(results_root / "xgboost_feature_importance.csv", index=False)

    run_metadata = {
        "XGBoost": {
            "training_time_sec": xgb_time,
            "peak_vram_gb": None,
            "best_epoch": int(getattr(xgb_model, "best_iteration", -1)) + 1,
            "best_validation_loss": float(getattr(xgb_model, "best_score", np.nan)),
            "num_parameters": None,
            "device_name": "CPU",
        },
        "MLP": {
            **mlp_training.__dict__,
            "history": None,
            "peak_vram_gb": (
                mlp_training.peak_vram_gb
                if np.isfinite(mlp_training.peak_vram_gb)
                else None
            ),
            "num_parameters": mlp_parameters,
        },
        "Hybrid MLP-KAN": {
            **hybrid_training.__dict__,
            "history": None,
            "peak_vram_gb": (
                hybrid_training.peak_vram_gb
                if np.isfinite(hybrid_training.peak_vram_gb)
                else None
            ),
            "num_parameters": hybrid_parameters,
        },
    }
    (results_root / "training_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    if not args.evaluate_holdout:
        print("Models and validation-selected checkpoints saved. Holdout answer key was not loaded.")
        return

    # Final boundary: no test label is loaded before all settings/checkpoints above are frozen.
    answers = load_holdout_targets(ROOT, splits.test_features["record_id"])
    answer_lookup = answers.set_index("record_id")["dielectric_constant"]
    actual = splits.test_features["record_id"].map(answer_lookup).to_numpy(dtype=np.float64)
    predictions = {
        "XGBoost": xgb_model.predict(matrices.test_all).reshape(-1),
        "MLP": predict_torch_model(mlp_model, (matrices.test_all,)),
        "Hybrid MLP-KAN": predict_torch_model(
            hybrid_model, (matrices.test_fp, matrices.test_continuous)
        ),
    }
    for model_name, prediction in predictions.items():
        if prediction.shape != actual.shape or not np.isfinite(prediction).all():
            raise RuntimeError(f"Invalid final prediction from {model_name}: {prediction.shape}")

    comparison_rows = []
    for model_name, prediction in predictions.items():
        row = {"model": model_name, **regression_metrics(actual, prediction)}
        row.update(run_metadata[model_name])
        row.pop("history", None)
        row.pop("device_name", None)
        row.pop("epochs_ran", None)
        row.pop("best_validation_loss", None)
        comparison_rows.append(row)
        filename = {
            "XGBoost": "xgboost",
            "MLP": "mlp",
            "Hybrid MLP-KAN": "hybrid_kan",
        }[model_name]
        save_actual_vs_predicted(
            actual,
            prediction,
            figures_root / f"{filename}_actual_vs_pred.png",
            f"{model_name}: actual vs predicted",
        )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(results_root / "model_comparison.csv", index=False)
    save_metric_bars(comparison, figures_root)

    prediction_table = pd.DataFrame(
        {
            "polymer_id": splits.test_features["polymer_id"],
            "polymer_name": splits.test_features["polymer_name"],
            "smiles": splits.test_features["canonical_structure"],
            "record_id": splits.test_features["record_id"],
            "source_id": splits.test_features["source_id"],
            "actual_epsilon": actual,
            "xgboost_prediction": predictions["XGBoost"],
            "mlp_prediction": predictions["MLP"],
            "hybrid_kan_prediction": predictions["Hybrid MLP-KAN"],
        }
    )
    prediction_table.to_csv(results_root / "test_predictions.csv", index=False)
    print(comparison.to_string(index=False))
    print(f"Results written under {results_root}")


if __name__ == "__main__":
    main()
