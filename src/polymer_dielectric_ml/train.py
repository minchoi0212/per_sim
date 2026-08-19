from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainingResult:
    history: dict[str, list[float]]
    training_time_sec: float
    peak_vram_gb: float
    best_epoch: int
    best_validation_loss: float
    epochs_ran: int
    device_name: str


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _as_tensors(arrays: tuple[np.ndarray, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(torch.as_tensor(array, dtype=torch.float32) for array in arrays)


def train_torch_model(
    model: nn.Module,
    train_inputs: tuple[np.ndarray, ...],
    train_targets: np.ndarray,
    validation_inputs: tuple[np.ndarray, ...],
    validation_targets: np.ndarray,
    checkpoint_path: Path,
    *,
    batch_size: int,
    max_epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    min_delta: float,
    random_state: int,
) -> TrainingResult:
    set_global_seed(random_state)
    device = select_device()
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        device_name = torch.cuda.get_device_name(device)
    else:
        device_name = "CPU (CUDA unavailable)"

    train_tensors = _as_tensors(train_inputs)
    target_tensor = torch.as_tensor(train_targets, dtype=torch.float32)
    dataset = TensorDataset(*train_tensors, target_tensor)
    generator = torch.Generator().manual_seed(random_state)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_tensors = tuple(tensor.to(device) for tensor in _as_tensors(validation_inputs))
    validation_target = torch.as_tensor(validation_targets, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    loss_function = nn.MSELoss()
    history = {"train_loss": [], "validation_loss": []}
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict | None = None
    epochs_without_improvement = 0
    started = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch in loader:
            *inputs, target = batch
            inputs = [item.to(device) for item in inputs]
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(*inputs)
            loss = loss_function(prediction, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(target)
            total_count += len(target)

        model.eval()
        with torch.no_grad():
            validation_prediction = model(*validation_tensors)
            validation_loss = loss_function(validation_prediction, validation_target).item()
        history["train_loss"].append(total_loss / total_count)
        history["validation_loss"].append(validation_loss)

        if validation_loss < best_loss - min_delta:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break

    elapsed = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("No valid validation checkpoint was produced.")
    model.load_state_dict(best_state)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "random_state": random_state,
        },
        checkpoint_path,
    )
    peak_vram = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else float("nan")
    )
    return TrainingResult(
        history=history,
        training_time_sec=elapsed,
        peak_vram_gb=peak_vram,
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        epochs_ran=len(history["train_loss"]),
        device_name=device_name,
    )


def predict_torch_model(model: nn.Module, inputs: tuple[np.ndarray, ...]) -> np.ndarray:
    device = next(model.parameters()).device
    tensors = tuple(tensor.to(device) for tensor in _as_tensors(inputs))
    model.eval()
    with torch.no_grad():
        prediction = model(*tensors).detach().cpu().numpy()
    return prediction.reshape(-1)
