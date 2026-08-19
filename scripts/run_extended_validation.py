#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

from polymer_dielectric_ml.config import ExperimentConfig
from polymer_dielectric_ml.data_utils import (
    DESCRIPTOR_COLUMNS,
    FINGERPRINT_COLUMNS,
    load_fixed_splits,
    load_holdout_targets,
)
from polymer_dielectric_ml.evaluation import regression_metrics
from polymer_dielectric_ml.extended import (
    fit_classical_models,
    fit_neural_model,
    fit_xgboost_model,
    metric_row,
    paired_cv_statistics,
    save_actual_vs_predicted_with_metrics,
    save_model_barplot,
    save_residual_figures,
    split_inner_validation,
    structure_group_split,
    write_json,
)
from polymer_dielectric_ml.train import set_global_seed


EXPERIMENT_NAME = "extended_validation_seed42"
EXPERIMENT_ROOT = ROOT / "experiments" / EXPERIMENT_NAME
RESULTS = EXPERIMENT_ROOT / "results"
FIGURES = EXPERIMENT_ROOT / "figures"
MODELS = EXPERIMENT_ROOT / "models"
SPLITS = EXPERIMENT_ROOT / "splits"


def safe_name(model_name: str) -> str:
    return model_name.lower().replace(" ", "_").replace("-", "_")


def load_all_labeled(splits) -> pd.DataFrame:
    answers = load_holdout_targets(ROOT, splits.test_features["record_id"])
    test = splits.test_features.merge(
        answers[["record_id", "dielectric_constant"]], on="record_id", how="left"
    )
    return pd.concat([splits.train, splits.validation, test], ignore_index=True)


def run_holdout(config: ExperimentConfig, splits) -> tuple[pd.DataFrame, pd.DataFrame]:
    archive = ROOT / "archives" / "2026-08-19_three_model_holdout_seed42"
    previous = pd.read_csv(archive / "results" / "test_predictions.csv")
    previous_metrics = pd.read_csv(archive / "results" / "model_comparison.csv")
    if set(previous["record_id"]) != set(splits.test_features["record_id"]):
        raise RuntimeError("Archived predictions do not match the fixed test record IDs.")
    previous = splits.test_features[["record_id"]].merge(previous, on="record_id", how="left")
    actual = previous["actual_epsilon"].to_numpy(float)

    baseline_predictions, baseline_metadata, baseline_models, preprocessor = fit_classical_models(
        splits.train, splits.test_features, config
    )
    joblib.dump(preprocessor, MODELS / "holdout_baseline_preprocessor.joblib")
    joblib.dump(baseline_models["Ridge"], MODELS / "holdout_ridge.joblib")
    joblib.dump(baseline_models["Random Forest"], MODELS / "holdout_random_forest.joblib")

    predictions = {
        "Ridge": baseline_predictions["Ridge"],
        "Random Forest": baseline_predictions["Random Forest"],
        "XGBoost": previous["xgboost_prediction"].to_numpy(float),
        "MLP": previous["mlp_prediction"].to_numpy(float),
        "Hybrid MLP-KAN": previous["hybrid_kan_prediction"].to_numpy(float),
    }
    metadata = {
        "Ridge": baseline_metadata["Ridge"],
        "Random Forest": baseline_metadata["Random Forest"],
    }
    for model in ["XGBoost", "MLP", "Hybrid MLP-KAN"]:
        old = previous_metrics.loc[previous_metrics["model"].eq(model)].iloc[0]
        metadata[model] = {
            "training_time_sec": float(old["training_time_sec"]),
            "peak_vram_gb": None,
            "best_epoch": None if pd.isna(old["best_epoch"]) else int(old["best_epoch"]),
            "num_parameters": (
                None if pd.isna(old["num_parameters"]) else int(old["num_parameters"])
            ),
            "result_source": "frozen archive; not retrained",
        }
    rows = [metric_row(name, actual, prediction, metadata[name]) for name, prediction in predictions.items()]
    holdout_results = pd.DataFrame(rows)
    holdout_results.to_csv(RESULTS / "holdout_results.csv", index=False)

    output = previous[
        ["record_id", "polymer_id", "polymer_name", "smiles", "source_id", "actual_epsilon"]
    ].copy()
    for model_name, prediction in predictions.items():
        output[f"{safe_name(model_name)}_prediction"] = prediction
        residual = actual - prediction
        output[f"{safe_name(model_name)}_residual"] = residual
        output[f"{safe_name(model_name)}_absolute_error"] = np.abs(residual)
        save_actual_vs_predicted_with_metrics(
            actual,
            prediction,
            model_name,
            FIGURES / f"actual_vs_predicted_{safe_name(model_name)}.png",
        )
        save_residual_figures(actual, prediction, model_name, FIGURES)
    output.to_csv(RESULTS / "holdout_predictions.csv", index=False)
    save_model_barplot(
        holdout_results, "RMSE", FIGURES / "model_performance_comparison.png", "Holdout RMSE"
    )

    error_rows = []
    for model_name, prediction in predictions.items():
        residual = actual - prediction
        ranked = np.argsort(np.abs(residual))[::-1][:10]
        for rank, index in enumerate(ranked, 1):
            row = output.iloc[index]
            error_rows.append(
                {
                    "model": model_name,
                    "error_rank": rank,
                    "record_id": row["record_id"],
                    "polymer_id": row["polymer_id"],
                    "polymer_name": row["polymer_name"],
                    "smiles": row["smiles"],
                    "actual_dielectric_constant": actual[index],
                    "predicted_dielectric_constant": prediction[index],
                    "residual": residual[index],
                    "absolute_error": abs(residual[index]),
                }
            )
    pd.DataFrame(error_rows).to_csv(RESULTS / "error_analysis.csv", index=False)

    bin_rows = []
    quantile_bins = pd.qcut(actual, q=4, duplicates="drop")
    for model_name, prediction in predictions.items():
        temporary = pd.DataFrame(
            {"actual": actual, "absolute_error": np.abs(actual - prediction), "bin": quantile_bins}
        )
        for interval, group in temporary.groupby("bin", observed=True):
            bin_rows.append(
                {
                    "model": model_name,
                    "actual_range": str(interval),
                    "n": len(group),
                    "mean_actual": group["actual"].mean(),
                    "MAE": group["absolute_error"].mean(),
                }
            )
    pd.DataFrame(bin_rows).to_csv(RESULTS / "error_by_dielectric_quartile.csv", index=False)
    high_threshold = float(np.quantile(actual, 0.75))
    high_rows = []
    for model_name, prediction in predictions.items():
        absolute_error = np.abs(actual - prediction)
        high_mae = float(absolute_error[actual >= high_threshold].mean())
        lower_mae = float(absolute_error[actual < high_threshold].mean())
        high_rows.append(
            {
                "model": model_name,
                "high_dielectric_threshold": high_threshold,
                "high_region_n": int((actual >= high_threshold).sum()),
                "lower_region_n": int((actual < high_threshold).sum()),
                "high_region_MAE": high_mae,
                "lower_region_MAE": lower_mae,
                "high_to_lower_MAE_ratio": high_mae / lower_mae,
            }
        )
    pd.DataFrame(high_rows).to_csv(RESULTS / "high_dielectric_error_summary.csv", index=False)
    return holdout_results, output


def write_data_leakage_audit(splits, all_labeled):
    split_parts = {
        "train": splits.train,
        "validation": splits.validation,
        "test": splits.test_features,
    }
    structure_sets = {
        name: set(part["canonical_structure"].dropna().astype(str))
        for name, part in split_parts.items()
    }
    group_sets = {
        name: set(part["polymer_group_id"].astype(str))
        for name, part in split_parts.items()
    }
    duplicate_structure_mask = all_labeled.duplicated("canonical_structure", keep=False)
    duplicate_rows = all_labeled.loc[
        duplicate_structure_mask,
        [
            "record_id",
            "polymer_id",
            "polymer_group_id",
            "canonical_structure",
            "source_id",
            "source_row_id",
            "dielectric_constant",
            "frequency_hz",
            "temperature_k",
        ],
    ].sort_values(["canonical_structure", "record_id"])
    duplicate_rows.to_csv(RESULTS / "duplicate_structure_report.csv", index=False)
    audit = {
        "total_rows": len(all_labeled),
        "unique_record_ids": int(all_labeled["record_id"].nunique()),
        "duplicate_record_id_rows": int(all_labeled.duplicated("record_id", keep=False).sum()),
        "unique_polymer_ids": int(all_labeled["polymer_id"].nunique()),
        "polymer_id_duplicate_rows": int(all_labeled.duplicated("polymer_id", keep=False).sum()),
        "unique_canonical_structures": int(all_labeled["canonical_structure"].nunique()),
        "canonical_structure_duplicate_rows": int(duplicate_structure_mask.sum()),
        "canonical_structures_with_multiple_rows": int(
            (all_labeled["canonical_structure"].value_counts() > 1).sum()
        ),
        "unique_polymer_groups": int(all_labeled["polymer_group_id"].nunique()),
        "polymer_group_duplicate_rows": int(
            all_labeled.duplicated("polymer_group_id", keep=False).sum()
        ),
        "possible_duplicate_flag_rows": int(all_labeled["possible_duplicate"].fillna(False).sum()),
        "fixed_split_exact_structure_overlap": {
            "train_validation": len(structure_sets["train"] & structure_sets["validation"]),
            "train_test": len(structure_sets["train"] & structure_sets["test"]),
            "validation_test": len(structure_sets["validation"] & structure_sets["test"]),
        },
        "fixed_split_polymer_group_overlap": {
            "train_validation": len(group_sets["train"] & group_sets["validation"]),
            "train_test": len(group_sets["train"] & group_sets["test"]),
            "validation_test": len(group_sets["validation"] & group_sets["test"]),
        },
        "observed_frequency_rows": int(all_labeled["frequency_hz"].notna().sum()),
        "observed_temperature_rows": int(all_labeled["temperature_k"].notna().sum()),
        "test_target_columns_present_in_feature_file": [
            column
            for column in splits.test_features.columns
            if column.lower() in {"dielectric_constant", "target", "actual_epsilon", "y"}
        ],
        "preprocessing_scope": (
            "Every scaler/imputer is fit inside the applicable training partition; "
            "CV neural/XGBoost preprocessing is fit on inner-train only."
        ),
        "feature_selection_using_target": False,
        "rows_deleted_as_duplicates_or_outliers": 0,
    }
    write_json(RESULTS / "data_leakage_audit.json", audit)
    return audit


def run_ablation(config: ExperimentConfig, splits, holdout_results, holdout_predictions):
    actual = holdout_predictions["actual_epsilon"].to_numpy(float)
    matched_prediction, matched_metadata, matched_model, matched_preprocessor = fit_neural_model(
        "Parameter-matched MLP",
        splits.train,
        splits.validation,
        splits.test_features,
        MODELS / "ablation_parameter_matched_mlp.pt",
        config,
        mlp_dims=config.parameter_matched_mlp_dims,
    )
    joblib.dump(matched_preprocessor, MODELS / "ablation_parameter_matched_preprocessor.joblib")
    rows = []
    for name in ["MLP", "Hybrid MLP-KAN"]:
        source = holdout_results.loc[holdout_results["model"].eq(name)].iloc[0].to_dict()
        rows.append(source)
    matched_row = metric_row(
        "Parameter-matched MLP", actual, matched_prediction, matched_metadata
    )
    for key in ["history", "best_validation_loss", "epochs_ran", "device_name"]:
        matched_row.pop(key, None)
    rows.insert(1, matched_row)
    ablation = pd.DataFrame(rows)
    ablation.to_csv(RESULTS / "ablation_results.csv", index=False)
    save_actual_vs_predicted_with_metrics(
        actual,
        matched_prediction,
        "Parameter-matched MLP",
        FIGURES / "actual_vs_predicted_parameter_matched_mlp.png",
    )
    save_model_barplot(ablation, "RMSE", FIGURES / "ablation_comparison.png", "KAN ablation RMSE")
    return ablation


def run_cross_validation(config: ExperimentConfig, splits):
    development = pd.concat([splits.train, splits.validation], ignore_index=True)
    outer = GroupKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    cv_rows, prediction_rows, manifest_rows = [], [], []
    for fold, (train_index, test_index) in enumerate(
        outer.split(development, groups=development["polymer_group_id"]), 1
    ):
        outer_train = development.iloc[train_index].copy()
        outer_test = development.iloc[test_index].copy()
        inner_train, inner_validation = split_inner_validation(
            outer_train, config.inner_validation_fraction, config.random_state + fold
        )
        train_groups = set(outer_train["polymer_group_id"])
        test_groups = set(outer_test["polymer_group_id"])
        if not train_groups.isdisjoint(test_groups):
            raise RuntimeError(f"Group leakage in CV fold {fold}")
        for record_id in outer_test["record_id"]:
            manifest_rows.append({"record_id": record_id, "fold": fold, "role": "outer_test"})

        classical_predictions, classical_metadata, _, _ = fit_classical_models(
            outer_train, outer_test, config
        )
        xgb_prediction, xgb_metadata, _, _ = fit_xgboost_model(
            inner_train, inner_validation, outer_test, config
        )
        mlp_prediction, mlp_metadata, _, _ = fit_neural_model(
            "MLP",
            inner_train,
            inner_validation,
            outer_test,
            MODELS / "cv" / f"fold_{fold}" / "mlp_best.pt",
            config,
        )
        hybrid_prediction, hybrid_metadata, _, _ = fit_neural_model(
            "Hybrid MLP-KAN",
            inner_train,
            inner_validation,
            outer_test,
            MODELS / "cv" / f"fold_{fold}" / "hybrid_kan_best.pt",
            config,
        )
        predictions = {
            **classical_predictions,
            "XGBoost": xgb_prediction,
            "MLP": mlp_prediction,
            "Hybrid MLP-KAN": hybrid_prediction,
        }
        metadata = {**classical_metadata, "XGBoost": xgb_metadata, "MLP": mlp_metadata, "Hybrid MLP-KAN": hybrid_metadata}
        actual = outer_test["dielectric_constant"].to_numpy(float)
        for model_name, prediction in predictions.items():
            row = metric_row(model_name, actual, prediction, metadata[model_name])
            row["fold"] = fold
            row["outer_train_rows"] = len(outer_train)
            row["inner_train_rows"] = len(inner_train) if model_name in {"XGBoost", "MLP", "Hybrid MLP-KAN"} else len(outer_train)
            row["inner_validation_rows"] = len(inner_validation) if model_name in {"XGBoost", "MLP", "Hybrid MLP-KAN"} else 0
            row["outer_test_rows"] = len(outer_test)
            row.pop("history", None)
            row.pop("best_validation_loss", None)
            row.pop("epochs_ran", None)
            row.pop("device_name", None)
            cv_rows.append(row)
            for record_id, actual_value, predicted_value in zip(
                outer_test["record_id"], actual, prediction
            ):
                prediction_rows.append(
                    {
                        "fold": fold,
                        "model": model_name,
                        "record_id": record_id,
                        "actual_epsilon": actual_value,
                        "prediction": predicted_value,
                        "residual": actual_value - predicted_value,
                    }
                )
    cv_results = pd.DataFrame(cv_rows)
    cv_results.to_csv(RESULTS / "cross_validation_results.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(RESULTS / "cross_validation_predictions.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(SPLITS / "cv_fold_manifest.csv", index=False)
    summary = (
        cv_results.groupby("model")
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            R2_mean=("R2", "mean"),
            R2_std=("R2", "std"),
            mean_training_time_sec=("training_time_sec", "mean"),
        )
        .reset_index()
    )
    for metric in ["RMSE", "MAE", "R2"]:
        summary[f"{metric}_mean_std"] = summary.apply(
            lambda row: f"{row[f'{metric}_mean']:.4f} ± {row[f'{metric}_std']:.4f}", axis=1
        )
    summary.to_csv(RESULTS / "cross_validation_summary.csv", index=False)
    paired_cv_statistics(cv_results).to_csv(RESULTS / "statistical_comparison.csv", index=False)
    fig, axis = plt.subplots(figsize=(8, 4.8))
    axis.bar(
        summary["model"],
        summary["RMSE_mean"],
        yerr=summary["RMSE_std"],
        capsize=4,
    )
    axis.set(ylabel="RMSE mean ± std", title="5-fold group cross-validation")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "cv_performance.png", dpi=300)
    plt.close(fig)
    return cv_results, summary


def run_structure_experiment(config: ExperimentConfig, all_labeled, holdout_results):
    train, validation, test, diagnostics = structure_group_split(
        all_labeled, config.structure_similarity_threshold, config.random_state
    )
    manifest = pd.concat(
        [
            train[["record_id", "polymer_group_id", "structure_cluster_id"]].assign(split="train"),
            validation[["record_id", "polymer_group_id", "structure_cluster_id"]].assign(split="validation"),
            test[["record_id", "polymer_group_id", "structure_cluster_id"]].assign(split="test"),
        ],
        ignore_index=True,
    )
    manifest.to_csv(SPLITS / "structure_split_manifest.csv", index=False)
    write_json(SPLITS / "structure_split_summary.json", diagnostics)

    classical_predictions, classical_metadata, classical_models, preprocessor = fit_classical_models(
        train, test, config
    )
    xgb_prediction, xgb_metadata, xgb_model, _ = fit_xgboost_model(
        train, validation, test, config
    )
    mlp_prediction, mlp_metadata, mlp_model, _ = fit_neural_model(
        "MLP", train, validation, test, MODELS / "structure_mlp_best.pt", config
    )
    hybrid_prediction, hybrid_metadata, hybrid_model, _ = fit_neural_model(
        "Hybrid MLP-KAN",
        train,
        validation,
        test,
        MODELS / "structure_hybrid_kan_best.pt",
        config,
    )
    joblib.dump(preprocessor, MODELS / "structure_baseline_preprocessor.joblib")
    joblib.dump(classical_models["Ridge"], MODELS / "structure_ridge.joblib")
    joblib.dump(classical_models["Random Forest"], MODELS / "structure_random_forest.joblib")
    xgb_model.save_model(MODELS / "structure_xgboost.json")
    predictions = {
        **classical_predictions,
        "XGBoost": xgb_prediction,
        "MLP": mlp_prediction,
        "Hybrid MLP-KAN": hybrid_prediction,
    }
    metadata = {**classical_metadata, "XGBoost": xgb_metadata, "MLP": mlp_metadata, "Hybrid MLP-KAN": hybrid_metadata}
    actual = test["dielectric_constant"].to_numpy(float)
    rows = []
    prediction_table = test[
        ["record_id", "polymer_id", "polymer_name", "canonical_structure", "dielectric_constant", "structure_cluster_id"]
    ].copy()
    for model_name, prediction in predictions.items():
        row = metric_row(model_name, actual, prediction, metadata[model_name])
        row.pop("history", None)
        row.pop("best_validation_loss", None)
        row.pop("epochs_ran", None)
        row.pop("device_name", None)
        rows.append(row)
        prediction_table[f"{safe_name(model_name)}_prediction"] = prediction
    structure_results = pd.DataFrame(rows)
    structure_results.to_csv(RESULTS / "structure_split_results.csv", index=False)
    prediction_table.to_csv(RESULTS / "structure_split_predictions.csv", index=False)
    comparison = holdout_results[["model", "RMSE", "R2"]].merge(
        structure_results[["model", "RMSE", "R2"]], on="model", suffixes=("_random", "_structure")
    )
    comparison["RMSE_increase_percent"] = (
        (comparison["RMSE_structure"] - comparison["RMSE_random"])
        / comparison["RMSE_random"]
        * 100
    )
    comparison["R2_change"] = comparison["R2_structure"] - comparison["R2_random"]
    comparison.to_csv(RESULTS / "random_vs_structure_split.csv", index=False)
    fig, axis = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(comparison))
    width = 0.36
    axis.bar(x - width / 2, comparison["RMSE_random"], width, label="Fixed holdout")
    axis.bar(x + width / 2, comparison["RMSE_structure"], width, label="Structure split")
    axis.set_xticks(x, comparison["model"], rotation=20)
    axis.set(ylabel="RMSE", title="Fixed holdout vs structure-cluster split")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "random_vs_structure_split.png", dpi=300)
    plt.close(fig)
    return structure_results, comparison, diagnostics


def run_robustness(config: ExperimentConfig, splits):
    experiments = [
        ("baseline", "none", {}, config),
        ("lower_learning_rate", "learning_rate=5e-4", {"learning_rate": 5e-4}, config),
        ("smaller_kan", "kan_hidden_dims=(5,3)", {"kan_dims": (5, 3)}, config),
        ("smaller_grid", "grid_size=3", {"grid_size": 3}, config),
        ("larger_grid", "grid_size=7", {"grid_size": 7}, config),
    ]
    rows = []
    actual = splits.validation["dielectric_constant"].to_numpy(float)
    # Robustness is validation-only: train is internally split so the reported validation is never used for early stopping.
    inner_train, inner_validation = split_inner_validation(
        splits.train, config.inner_validation_fraction, config.random_state + 900
    )
    for experiment, changed, kwargs, experiment_config in experiments:
        prediction, metadata, _, _ = fit_neural_model(
            "Hybrid MLP-KAN",
            inner_train,
            inner_validation,
            splits.validation,
            MODELS / "robustness" / f"{experiment}.pt",
            experiment_config,
            **kwargs,
        )
        row = metric_row(experiment, actual, prediction, metadata)
        row["changed_parameter"] = changed
        row["evaluation_split"] = "fixed validation only"
        row.pop("history", None)
        row.pop("best_validation_loss", None)
        row.pop("epochs_ran", None)
        row.pop("device_name", None)
        rows.append(row)
    robustness = pd.DataFrame(rows)
    robustness.to_csv(RESULTS / "hyperparameter_robustness.csv", index=False)
    save_model_barplot(
        robustness,
        "RMSE",
        FIGURES / "hyperparameter_robustness.png",
        "Hybrid MLP-KAN robustness (validation only)",
    )
    return robustness


def run_importance_summary():
    source = ROOT / "archives" / "2026-08-19_three_model_holdout_seed42" / "results" / "xgboost_feature_importance.csv"
    importance = pd.read_csv(source)
    importance["feature_group"] = np.where(
        importance["feature"].isin(DESCRIPTOR_COLUMNS), "RDKit descriptor", "Morgan fingerprint bit"
    )
    importance.to_csv(RESULTS / "xgboost_feature_importance.csv", index=False)
    group_summary = importance.groupby("feature_group", as_index=False)["gain_importance"].sum()
    group_summary.to_csv(RESULTS / "xgboost_importance_by_feature_group.csv", index=False)
    descriptors = importance.loc[importance["feature"].isin(DESCRIPTOR_COLUMNS)].sort_values(
        "gain_importance", ascending=False
    )
    descriptors.to_csv(RESULTS / "xgboost_descriptor_importance.csv", index=False)
    fig, axis = plt.subplots(figsize=(7, 4.5))
    plot_data = descriptors.sort_values("gain_importance")
    axis.barh(plot_data["feature"], plot_data["gain_importance"])
    axis.set(xlabel="Gain importance", title="XGBoost RDKit descriptor importance")
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "xgboost_descriptor_importance.png", dpi=300)
    plt.close(fig)
    shutil.copy2(
        ROOT / "archives" / "2026-08-19_three_model_holdout_seed42" / "figures" / "xgboost_feature_importance.png",
        FIGURES / "xgboost_feature_importance.png",
    )
    (RESULTS / "interpretability_notes.md").write_text(
        """# XGBoost interpretation notes

Gain importance is reported for all 1033 input features and separately for the
nine RDKit descriptors. SHAP was not generated because `shap` is not installed
in the validated environment and the gain analysis already runs without adding
a heavy optional dependency. Morgan bit-to-substructure drawings were not
fabricated: the processed table stores bits but not the original RDKit `bitInfo`
atom-radius environments, and polymer repeat-unit dummy atoms require a separate
validated mapping workflow.
""",
        encoding="utf-8",
    )


def write_paper_tables(holdout, cv_summary, ablation, generalization):
    table_root = RESULTS / "paper_tables"
    table_root.mkdir(exist_ok=True)
    holdout.to_csv(table_root / "table_1_holdout_performance.csv", index=False)
    cv_summary.to_csv(table_root / "table_2_cross_validation.csv", index=False)
    ablation.to_csv(table_root / "table_3_ablation.csv", index=False)
    generalization.to_csv(table_root / "table_4_generalization.csv", index=False)
    holdout[
        ["model", "training_time_sec", "peak_vram_gb", "best_epoch", "num_parameters"]
    ].to_csv(table_root / "table_5_computational_cost.csv", index=False)


def write_interpretation(holdout, cv_summary, ablation, generalization, holdout_predictions):
    by_model = holdout.set_index("model")
    mlp = by_model.loc["MLP"]
    hybrid = by_model.loc["Hybrid MLP-KAN"]
    xgb = by_model.loc["XGBoost"]
    matched = ablation.set_index("model").loc["Parameter-matched MLP"]
    actual = holdout_predictions["actual_epsilon"].to_numpy(float)
    hybrid_prediction = holdout_predictions["hybrid_mlp_kan_prediction"].to_numpy(float)
    high_threshold = float(np.quantile(actual, 0.75))
    hybrid_absolute_error = np.abs(actual - hybrid_prediction)
    high_mae = float(hybrid_absolute_error[actual >= high_threshold].mean())
    lower_mae = float(hybrid_absolute_error[actual < high_threshold].mean())
    metrics = {
        "best_holdout_rmse_model": holdout.loc[holdout["RMSE"].idxmin(), "model"],
        "best_holdout_r2_model": holdout.loc[holdout["R2"].idxmax(), "model"],
        "hybrid_vs_mlp_rmse_reduction_percent": float((mlp.RMSE - hybrid.RMSE) / mlp.RMSE * 100),
        "hybrid_vs_mlp_mae_reduction_percent": float((mlp.MAE - hybrid.MAE) / mlp.MAE * 100),
        "hybrid_vs_mlp_r2_change": float(hybrid.R2 - mlp.R2),
        "hybrid_vs_xgboost_rmse_difference_percent": float((hybrid.RMSE - xgb.RMSE) / xgb.RMSE * 100),
        "hybrid_parameter_reduction_vs_mlp_percent": float(
            (mlp.num_parameters - hybrid.num_parameters) / mlp.num_parameters * 100
        ),
        "hybrid_vs_parameter_matched_rmse_reduction_percent": float(
            (matched.RMSE - hybrid.RMSE) / matched.RMSE * 100
        ),
        "cv_best_mean_rmse_model": cv_summary.loc[cv_summary["RMSE_mean"].idxmin(), "model"],
        "cv_largest_rmse_std_model": cv_summary.loc[cv_summary["RMSE_std"].idxmax(), "model"],
        "high_dielectric_threshold": high_threshold,
        "hybrid_high_region_mae": high_mae,
        "hybrid_lower_region_mae": lower_mae,
        "hybrid_high_to_lower_mae_ratio": high_mae / lower_mae,
    }
    write_json(RESULTS / "key_interpretation_numbers.json", metrics)
    lines = ["# Automatically generated result interpretation", ""]
    for key, value in metrics.items():
        lines.append(f"- **{key}:** {value:.4f}" if isinstance(value, float) else f"- **{key}:** {value}")
    lines.extend(
        [
            "",
            "These values are descriptive, not a preselected conclusion. Five CV folds provide limited power,",
            "and fold scores are correlated because training sets overlap. Structure-split degradation is",
            "reported in `random_vs_structure_split.csv`. High-dielectric error is summarized in",
            "`error_by_dielectric_quartile.csv`.",
        ]
    )
    (RESULTS / "automatic_interpretation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    for path in [RESULTS, FIGURES, MODELS, SPLITS]:
        path.mkdir(parents=True, exist_ok=True)
    config = ExperimentConfig()
    set_global_seed(config.random_state)
    splits = load_fixed_splits(ROOT)
    all_labeled = load_all_labeled(splits)
    write_data_leakage_audit(splits, all_labeled)
    write_json(
        RESULTS / "experiment_config.json",
        {
            "experiment_name": EXPERIMENT_NAME,
            "config": config.as_dict(),
            "cv_scope": "fixed train + validation only (472 rows); holdout labels excluded",
            "structure_scope": "all 556 labeled rows; clustering uses fingerprints only, never targets",
            "shap_generated": False,
        },
    )

    print("[1/6] Holdout baselines and residual analysis")
    holdout, holdout_predictions = run_holdout(config, splits)
    print("[2/6] KAN ablation")
    ablation = run_ablation(config, splits, holdout, holdout_predictions)
    print("[3/6] Five-fold group cross-validation")
    cv_results, cv_summary = run_cross_validation(config, splits)
    print("[4/6] Structure-cluster split")
    structure_results, generalization, structure_diagnostics = run_structure_experiment(
        config, all_labeled, holdout
    )
    print("[5/6] Hybrid robustness and feature importance")
    robustness = run_robustness(config, splits)
    run_importance_summary()
    print("[6/6] Paper tables and automatic interpretation")
    write_paper_tables(holdout, cv_summary, ablation, generalization)
    write_interpretation(holdout, cv_summary, ablation, generalization, holdout_predictions)
    print(holdout[["model", "RMSE", "MAE", "R2"]].to_string(index=False))
    print("\nCV summary")
    print(cv_summary[["model", "RMSE_mean_std", "MAE_mean_std", "R2_mean_std"]].to_string(index=False))
    print(f"\n[WROTE] {EXPERIMENT_ROOT}")


if __name__ == "__main__":
    main()
