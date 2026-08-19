from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

from .config import ExperimentConfig
from .data_utils import FINGERPRINT_COLUMNS, FeaturePreprocessor
from .evaluation import regression_metrics
from .models import HybridMLPKAN, MLPRegressor, count_trainable_parameters
from .train import predict_torch_model, train_torch_model


class StableDualRidge:
    """Exact L2 ridge solution in dual form for n_features > n_samples.

    Elementwise/einsum operations avoid a spurious Accelerate-BLAS matmul
    overflow warning observed in the validated macOS environment.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)

    def fit(self, features: np.ndarray, target: np.ndarray) -> "StableDualRidge":
        features = np.asarray(features, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        self.feature_mean_ = features.mean(axis=0)
        self.target_mean_ = float(target.mean())
        centered_features = features - self.feature_mean_
        centered_target = target - self.target_mean_
        gram = np.einsum("ik,jk->ij", centered_features, centered_features, optimize=True)
        gram.flat[:: len(gram) + 1] += self.alpha
        dual_coefficients = np.linalg.solve(gram, centered_target)
        self.coef_ = np.einsum(
            "ij,i->j", centered_features, dual_coefficients, optimize=True
        )
        self.intercept_ = self.target_mean_ - float(
            np.sum(self.feature_mean_ * self.coef_)
        )
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        return np.einsum("ij,j->i", features, self.coef_, optimize=True) + self.intercept_


def split_inner_validation(
    frame: pd.DataFrame, validation_fraction: float, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=validation_fraction, random_state=random_state
    )
    train_index, validation_index = next(
        splitter.split(frame, groups=frame["polymer_group_id"])
    )
    return frame.iloc[train_index].copy(), frame.iloc[validation_index].copy()


def make_xgboost(config: ExperimentConfig) -> XGBRegressor:
    return XGBRegressor(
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


def fit_classical_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    config: ExperimentConfig,
) -> tuple[dict[str, np.ndarray], dict[str, dict], dict[str, object], FeaturePreprocessor]:
    preprocessor = FeaturePreprocessor()
    preprocessor.fit(train)
    train_all, _, _ = preprocessor.transform(train)
    test_all, _, _ = preprocessor.transform(test)
    target = train["dielectric_constant"].to_numpy(np.float32)
    models = {
        "Ridge": StableDualRidge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=config.random_forest_estimators,
            random_state=config.random_state,
            n_jobs=1,
        ),
    }
    predictions: dict[str, np.ndarray] = {}
    metadata: dict[str, dict] = {}
    for name, model in models.items():
        if name == "Ridge":
            # Use float64 for the underdetermined 1033-feature linear system.
            # This avoids float32 BLAS overflow warnings without changing alpha.
            fit_features = train_all.astype(np.float64)
            fit_target = target.astype(np.float64)
            prediction_features = test_all.astype(np.float64)
        else:
            fit_features = train_all
            fit_target = target
            prediction_features = test_all
        started = time.perf_counter()
        model.fit(fit_features, fit_target)
        elapsed = time.perf_counter() - started
        predictions[name] = np.asarray(model.predict(prediction_features)).reshape(-1)
        metadata[name] = {
            "training_time_sec": elapsed,
            "best_epoch": None,
            "num_parameters": None,
            "peak_vram_gb": None,
        }
    return predictions, metadata, models, preprocessor


def fit_xgboost_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    config: ExperimentConfig,
) -> tuple[np.ndarray, dict, XGBRegressor, FeaturePreprocessor]:
    preprocessor = FeaturePreprocessor()
    preprocessor.fit(train)
    x_train, _, _ = preprocessor.transform(train)
    x_validation, _, _ = preprocessor.transform(validation)
    x_test, _, _ = preprocessor.transform(test)
    y_train = train["dielectric_constant"].to_numpy(np.float32)
    y_validation = validation["dielectric_constant"].to_numpy(np.float32)
    model = make_xgboost(config)
    started = time.perf_counter()
    model.fit(x_train, y_train, eval_set=[(x_validation, y_validation)], verbose=False)
    elapsed = time.perf_counter() - started
    prediction = np.asarray(model.predict(x_test)).reshape(-1)
    metadata = {
        "training_time_sec": elapsed,
        "best_epoch": int(model.best_iteration) + 1,
        "num_parameters": None,
        "peak_vram_gb": None,
    }
    return prediction, metadata, model, preprocessor


def fit_neural_model(
    model_name: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    checkpoint_path: Path,
    config: ExperimentConfig,
    *,
    mlp_dims: tuple[int, ...] | None = None,
    kan_dims: tuple[int, ...] | None = None,
    grid_size: int | None = None,
    learning_rate: float | None = None,
) -> tuple[np.ndarray, dict, torch.nn.Module, FeaturePreprocessor]:
    preprocessor = FeaturePreprocessor()
    preprocessor.fit(train)
    train_all, train_fp, train_cont = preprocessor.transform(train)
    val_all, val_fp, val_cont = preprocessor.transform(validation)
    test_all, test_fp, test_cont = preprocessor.transform(test)
    y_train = train["dielectric_constant"].to_numpy(np.float32)
    y_validation = validation["dielectric_constant"].to_numpy(np.float32)

    if model_name in {"MLP", "Parameter-matched MLP"}:
        dims = mlp_dims or config.mlp_hidden_dims
        model = MLPRegressor(train_all.shape[1], dims)
        train_inputs = (train_all,)
        validation_inputs = (val_all,)
        test_inputs = (test_all,)
    elif model_name == "Hybrid MLP-KAN":
        model = HybridMLPKAN(
            fingerprint_dim=train_fp.shape[1],
            continuous_dim=train_cont.shape[1],
            fp_encoder_dims=config.fp_encoder_dims,
            kan_hidden_dims=kan_dims or config.kan_hidden_dims,
            grid_size=grid_size or config.kan_grid_size,
            spline_order=config.kan_spline_order,
        )
        train_inputs = (train_fp, train_cont)
        validation_inputs = (val_fp, val_cont)
        test_inputs = (test_fp, test_cont)
    else:
        raise ValueError(f"Unsupported neural model: {model_name}")

    parameters = count_trainable_parameters(model)
    training = train_torch_model(
        model,
        train_inputs,
        y_train,
        validation_inputs,
        y_validation,
        checkpoint_path,
        batch_size=config.batch_size,
        max_epochs=config.max_epochs,
        learning_rate=learning_rate or config.learning_rate,
        weight_decay=config.weight_decay,
        patience=config.patience,
        min_delta=config.min_delta,
        random_state=config.random_state,
    )
    prediction = predict_torch_model(model, test_inputs)
    metadata = {
        "training_time_sec": training.training_time_sec,
        "best_epoch": training.best_epoch,
        "num_parameters": parameters,
        "peak_vram_gb": (
            training.peak_vram_gb if np.isfinite(training.peak_vram_gb) else None
        ),
        "best_validation_loss": training.best_validation_loss,
        "epochs_ran": training.epochs_ran,
        "device_name": training.device_name,
        "history": training.history,
    }
    return prediction, metadata, model, preprocessor


def metric_row(
    model_name: str, actual: np.ndarray, prediction: np.ndarray, metadata: dict
) -> dict:
    if prediction.shape != actual.shape or not np.isfinite(prediction).all():
        raise RuntimeError(f"Invalid predictions for {model_name}")
    return {"model": model_name, **regression_metrics(actual, prediction), **metadata}


def connected_similarity_clusters(
    frame: pd.DataFrame, threshold: float
) -> tuple[pd.Series, dict]:
    representatives = frame.drop_duplicates("polymer_group_id").reset_index(drop=True)
    fingerprint = representatives[FINGERPRINT_COLUMNS].to_numpy(np.int16)
    intersection = fingerprint @ fingerprint.T
    on_bits = fingerprint.sum(axis=1)
    union = on_bits[:, None] + on_bits[None, :] - intersection
    similarity = np.divide(
        intersection,
        union,
        out=np.ones_like(intersection, dtype=float),
        where=union != 0,
    )
    parent = np.arange(len(representatives))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return int(index)

    def union_sets(first: int, second: int) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    first_indices, second_indices = np.where(np.triu(similarity >= threshold, 1))
    for first, second in zip(first_indices, second_indices):
        union_sets(int(first), int(second))
    roots = [find(index) for index in range(len(representatives))]
    ordered_roots = {
        root: cluster_index
        for cluster_index, root in enumerate(sorted(set(roots)))
    }
    representatives["structure_cluster_id"] = [
        f"SC_{ordered_roots[root]:04d}" for root in roots
    ]
    mapping = representatives.set_index("polymer_group_id")["structure_cluster_id"]
    assignments = frame["polymer_group_id"].map(mapping)
    sizes = representatives["structure_cluster_id"].value_counts()
    diagnostics = {
        "similarity_threshold": threshold,
        "unique_polymer_groups": len(representatives),
        "structure_clusters": int(sizes.size),
        "largest_cluster_groups": int(sizes.max()),
        "singleton_clusters": int((sizes == 1).sum()),
        "similar_pairs_at_or_above_threshold": int(len(first_indices)),
    }
    return assignments, diagnostics


def structure_group_split(
    frame: pd.DataFrame, threshold: float, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    assignments, diagnostics = connected_similarity_clusters(frame, threshold)
    clustered = frame.copy()
    clustered["structure_cluster_id"] = assignments.values
    first = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=random_state)
    train_index, heldout_index = next(
        first.split(clustered, groups=clustered["structure_cluster_id"])
    )
    train = clustered.iloc[train_index].copy()
    heldout = clustered.iloc[heldout_index].copy()
    second = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=random_state)
    validation_index, test_index = next(
        second.split(heldout, groups=heldout["structure_cluster_id"])
    )
    validation = heldout.iloc[validation_index].copy()
    test = heldout.iloc[test_index].copy()
    cluster_sets = [set(part["structure_cluster_id"]) for part in (train, validation, test)]
    if not (
        cluster_sets[0].isdisjoint(cluster_sets[1])
        and cluster_sets[0].isdisjoint(cluster_sets[2])
        and cluster_sets[1].isdisjoint(cluster_sets[2])
    ):
        raise RuntimeError("Structure cluster leakage across partitions.")
    diagnostics["rows"] = {
        "train": len(train),
        "validation": len(validation),
        "test": len(test),
    }
    diagnostics["clusters"] = {
        "train": train["structure_cluster_id"].nunique(),
        "validation": validation["structure_cluster_id"].nunique(),
        "test": test["structure_cluster_id"].nunique(),
    }
    diagnostics["cluster_overlap_count"] = 0

    def maximum_cross_similarity(first: pd.DataFrame, second: pd.DataFrame) -> float:
        first_fp = first.drop_duplicates("polymer_group_id")[FINGERPRINT_COLUMNS].to_numpy(
            np.int16
        )
        second_fp = second.drop_duplicates("polymer_group_id")[FINGERPRINT_COLUMNS].to_numpy(
            np.int16
        )
        intersection = first_fp @ second_fp.T
        union = (
            first_fp.sum(axis=1)[:, None]
            + second_fp.sum(axis=1)[None, :]
            - intersection
        )
        similarity = np.divide(
            intersection,
            union,
            out=np.ones_like(intersection, dtype=float),
            where=union != 0,
        )
        return float(similarity.max())

    diagnostics["maximum_cross_split_tanimoto"] = {
        "train_validation": maximum_cross_similarity(train, validation),
        "train_test": maximum_cross_similarity(train, test),
        "validation_test": maximum_cross_similarity(validation, test),
    }
    if "dielectric_constant" in clustered:
        diagnostics["target_summary_after_structure_only_split"] = {
            name: {
                "mean": float(part["dielectric_constant"].mean()),
                "std": float(part["dielectric_constant"].std()),
                "min": float(part["dielectric_constant"].min()),
                "max": float(part["dielectric_constant"].max()),
            }
            for name, part in [
                ("train", train),
                ("validation", validation),
                ("test", test),
            ]
        }
    return train, validation, test, diagnostics


def save_actual_vs_predicted_with_metrics(
    actual: np.ndarray, prediction: np.ndarray, model_name: str, path: Path
) -> None:
    metrics = regression_metrics(actual, prediction)
    lower = float(min(actual.min(), prediction.min()))
    upper = float(max(actual.max(), prediction.max()))
    fig, axis = plt.subplots(figsize=(5.5, 5.5))
    axis.scatter(actual, prediction, s=28, alpha=0.72, edgecolor="none")
    axis.plot([lower, upper], [lower, upper], "k--", linewidth=1.1)
    axis.set(
        xlabel="Experimental dielectric constant",
        ylabel="Predicted dielectric constant",
        title=(
            f"{model_name}\nRMSE={metrics['RMSE']:.3f}, MAE={metrics['MAE']:.3f}, "
            f"R²={metrics['R2']:.3f}"
        ),
    )
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def save_residual_figures(
    actual: np.ndarray, prediction: np.ndarray, model_name: str, figure_root: Path
) -> None:
    residual = actual - prediction
    absolute_error = np.abs(residual)
    safe = model_name.lower().replace(" ", "_").replace("-", "_")
    plots = [
        (
            prediction,
            residual,
            "Predicted dielectric constant",
            "Residual (actual - predicted)",
            "Predicted vs residual",
            f"residual_{safe}.png",
        ),
        (
            actual,
            absolute_error,
            "Actual dielectric constant",
            "Absolute error",
            "Actual value vs absolute error",
            f"absolute_error_{safe}.png",
        ),
    ]
    for x_values, y_values, xlabel, ylabel, title, filename in plots:
        fig, axis = plt.subplots(figsize=(6, 4.5))
        axis.scatter(x_values, y_values, s=25, alpha=0.7, edgecolor="none")
        if "residual" in filename:
            axis.axhline(0, color="black", linestyle="--", linewidth=1)
        axis.set(xlabel=xlabel, ylabel=ylabel, title=f"{model_name}: {title}")
        axis.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(figure_root / filename, dpi=300)
        plt.close(fig)
    fig, axis = plt.subplots(figsize=(6, 4.5))
    axis.hist(residual, bins=18, edgecolor="white")
    axis.axvline(0, color="black", linestyle="--", linewidth=1)
    axis.set(
        xlabel="Residual (actual - predicted)",
        ylabel="Count",
        title=f"{model_name}: residual distribution",
    )
    fig.tight_layout()
    fig.savefig(figure_root / f"residual_histogram_{safe}.png", dpi=300)
    plt.close(fig)


def save_model_barplot(
    table: pd.DataFrame, metric: str, path: Path, title: str, model_column: str = "model"
) -> None:
    fig, axis = plt.subplots(figsize=(8, 4.8))
    values = table[metric].astype(float)
    bars = axis.bar(table[model_column], values)
    axis.set(ylabel=metric, title=title)
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.2)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.3f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def paired_cv_statistics(cv_results: pd.DataFrame) -> pd.DataFrame:
    pivot = cv_results.pivot(index="fold", columns="model", values="RMSE")
    rows = []
    for first, second in [
        ("MLP", "Hybrid MLP-KAN"),
        ("XGBoost", "Hybrid MLP-KAN"),
    ]:
        first_values = pivot[first].to_numpy()
        second_values = pivot[second].to_numpy()
        t_result = stats.ttest_rel(first_values, second_values)
        try:
            wilcoxon = stats.wilcoxon(first_values, second_values)
            wilcoxon_statistic, wilcoxon_p = wilcoxon.statistic, wilcoxon.pvalue
        except ValueError:
            wilcoxon_statistic, wilcoxon_p = np.nan, np.nan
        rows.append(
            {
                "comparison": f"{first} vs {second}",
                "metric": "RMSE",
                "folds": len(first_values),
                "mean_difference_first_minus_second": float(
                    np.mean(first_values - second_values)
                ),
                "paired_t_statistic": float(t_result.statistic),
                "paired_t_pvalue": float(t_result.pvalue),
                "wilcoxon_statistic": float(wilcoxon_statistic),
                "wilcoxon_pvalue": float(wilcoxon_p),
                "interpretation_limit": "Exploratory only; n=5 folds are not independent samples.",
            }
        )
    return pd.DataFrame(rows)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
