"""The CNN from the proposal (184,586 parameters)."""
from __future__ import annotations

import torch
from torch import nn


class CNN(nn.Module):
    """conv5x5(32) -> ReLU -> maxpool2 -> conv5x5(64) -> ReLU -> maxpool2 -> FC 1024-128-10.

    Both convolutions are 'valid' (no padding): 28 -> 24 -> 12 -> 8 -> 4, so the
    flattened feature size is 64 * 4 * 4 = 1024.
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 5), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 5), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(1024, 128), nn.ReLU(), nn.Linear(128, 10)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
