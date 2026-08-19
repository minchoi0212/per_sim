from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(actual, prediction)
    return {
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(actual, prediction)),
        "R2": float(r2_score(actual, prediction)),
    }


def save_training_curve(history: dict[str, list[float]], path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(epochs, history["train_loss"], label="Train MSE")
    axis.plot(epochs, history["validation_loss"], label="Validation MSE")
    axis.set(xlabel="Epoch", ylabel="MSE loss", title=title)
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def save_actual_vs_predicted(
    actual: np.ndarray, prediction: np.ndarray, path: Path, title: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lower = float(min(actual.min(), prediction.min()))
    upper = float(max(actual.max(), prediction.max()))
    fig, axis = plt.subplots(figsize=(5.5, 5.5))
    axis.scatter(actual, prediction, alpha=0.72, edgecolor="none")
    axis.plot([lower, upper], [lower, upper], "k--", linewidth=1.2, label="y = x")
    axis.set(
        xlabel="Experimental dielectric constant",
        ylabel="Predicted dielectric constant",
        title=title,
    )
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def save_metric_bars(comparison: pd.DataFrame, figures_root: Path) -> None:
    for metric, filename, ylabel in [
        ("RMSE", "rmse_comparison.png", "RMSE (lower is better)"),
        ("R2", "r2_comparison.png", "R² (higher is better)"),
    ]:
        fig, axis = plt.subplots(figsize=(7, 4.5))
        bars = axis.bar(comparison["model"], comparison[metric])
        axis.set(ylabel=ylabel, title=f"Model comparison: {metric}")
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, comparison[metric]):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:.3f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
            )
        fig.tight_layout()
        fig.savefig(figures_root / filename, dpi=300)
        plt.close(fig)


def save_xgboost_importance(model, feature_names: list[str], path: Path) -> pd.DataFrame:
    importance = pd.DataFrame(
        {"feature": feature_names, "gain_importance": model.feature_importances_}
    ).sort_values("gain_importance", ascending=False)
    top = importance.head(20).sort_values("gain_importance")
    fig, axis = plt.subplots(figsize=(8, 6))
    axis.barh(top["feature"], top["gain_importance"])
    axis.set(xlabel="Gain importance", title="XGBoost top-20 feature importance")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return importance
