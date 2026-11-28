"""Fusion MLP: concatenated encoder outputs -> a fixed 512-dimensional vector.

The input width is computed **once**, from the configuration, when the model is built::

    fusion_input_dim = player_dim + boss_dim
                       + (entity_dim  if use_entity_encoder  else 0)
                       + (terrain_dim if use_terrain_encoder else 0)

which is 448 with both optional encoders, 384 with entities only, 320 with terrain only and
256 with neither.  Disabled encoders contribute nothing at all -- there is no zero-filled
placeholder, so the first linear layer's ``in_features`` genuinely reflects the architecture.

The module is exactly::

    nn.Sequential(
        nn.Linear(fusion_input_dim, 256), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(256, 512), nn.ReLU(),
    )

The 512-wide output is the vector the PPO-facing GRU and heads consume.  Nothing is resized
inside ``forward``: the architecture and the input width are fixed for each model instance,
and the concatenation order is always Player, Boss, Entity (if enabled), Terrain (if enabled).
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["FusionMLP"]


class FusionMLP(nn.Module):
    """The fusion stack.  ``forward(x) -> Tensor[B, fusion_output_dim]``."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError(f"fusion input_dim must be >= 1, got {input_dim}")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"fusion input must have {self.input_dim} features, got {tuple(x.shape)}"
            )
        return self.net(x)
