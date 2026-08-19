from __future__ import annotations

import torch
from efficient_kan import KAN
from torch import nn


class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] = (128, 32)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for hidden in hidden_dims:
            layers.extend([nn.Linear(previous, hidden), nn.ReLU(), nn.Dropout(0.15)])
            previous = hidden
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


class HybridMLPKAN(nn.Module):
    def __init__(
        self,
        fingerprint_dim: int,
        continuous_dim: int,
        fp_encoder_dims: tuple[int, ...] = (64, 16),
        kan_hidden_dims: tuple[int, ...] = (8, 3),
        grid_size: int = 5,
        spline_order: int = 3,
    ) -> None:
        super().__init__()
        fp_layers: list[nn.Module] = []
        previous = fingerprint_dim
        for hidden in fp_encoder_dims:
            fp_layers.extend([nn.Linear(previous, hidden), nn.ReLU(), nn.Dropout(0.10)])
            previous = hidden
        self.fingerprint_encoder = nn.Sequential(*fp_layers)
        self.kan_branch = KAN(
            [continuous_dim, *kan_hidden_dims],
            grid_size=grid_size,
            spline_order=spline_order,
        )
        self.regression_head = nn.Linear(fp_encoder_dims[-1] + kan_hidden_dims[-1], 1)

    def forward(
        self, fingerprint: torch.Tensor, continuous: torch.Tensor
    ) -> torch.Tensor:
        fp_representation = self.fingerprint_encoder(fingerprint)
        continuous_representation = self.kan_branch(continuous)
        fused = torch.cat([fp_representation, continuous_representation], dim=1)
        return self.regression_head(fused).squeeze(-1)


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
