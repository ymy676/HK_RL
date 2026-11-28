"""Terrain encoder: the fixed-shape terrain array -> a fixed 64-dimensional vector.

Input
-----
The environment's ``terrain`` array and ``terrain_mask``, read by name through
:class:`~model.contract.FeatureLayout`.  Each row is an axis-aligned solid rectangle:

* continuous geometry -- the nearest point of the rectangle to the player centre, the
  rectangle centre offset, its size, and the edge-to-edge distance (0 when overlapping);
* ``type_vocab_onehot`` -- a closed-vocabulary one-hot over ``terrain_type_vocab``,
  projected by :class:`~model.encoders.categorical.OneHotProjection`.  Different terrain
  types are *not* treated as interchangeable and *not* treated as a scalar: each category
  has its own learned vector, and an unrecognised name keeps the documented all-zero
  one-hot rather than being mapped to a category.

No coordinate unit, world bound or arena semantic is invented: the values are the scaled
rectangles the contract defines, nothing more.

Aggregation
-----------
Per-entity geometry and type are concatenated, encoded by an MLP with a hidden layer to 64
dimensions, and aggregated with a **mask-aware mean** over real entities only.  Padded rows
are multiplied by zero before the sum, so they cannot contribute, and the mean divides by
the true entity count, so it is invariant to how many padding slots a frame happens to use.
An empty terrain list yields a deterministic, finite, learned *empty-terrain* vector.

Interface::

    terrain_encoder(terrain_obs, terrain_mask) -> Tensor[B, 64]
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig
from ..contract import FeatureLayout
from ..validation import check_padding_is_zero, feature_tensor, mask_tensor
from .categorical import OneHotProjection, index_buffer

__all__ = ["TerrainEncoder", "TERRAIN_TYPE_EMBED_DIM"]

TERRAIN_TYPE_EMBED_DIM = 8


class TerrainEncoder(nn.Module):
    """Encodes the terrain rectangles into one ``[B, config.terrain_dim]`` vector."""

    def __init__(self, config: ModelConfig, layout: FeatureLayout) -> None:
        super().__init__()
        self.config = config
        self.layout = layout

        self.type_projection = OneHotProjection(
            layout.num_terrain_types, TERRAIN_TYPE_EMBED_DIM, name="terrain.type_vocab_onehot"
        )
        self.register_buffer("continuous_idx", index_buffer(layout.terrain_continuous))

        per_entity_input = len(layout.terrain_continuous) + TERRAIN_TYPE_EMBED_DIM
        self.per_entity_input_dim = int(per_entity_input)
        self.output_dim = int(config.terrain_dim)
        self.entity_mlp = nn.Sequential(
            nn.Linear(self.per_entity_input_dim, self.output_dim),
            nn.ReLU(),
            nn.Linear(self.output_dim, self.output_dim),
            nn.ReLU(),
        )
        # Explicit learned representation of "this row has no terrain at all".
        self.empty_terrain = nn.Parameter(torch.zeros(self.output_dim))

    def forward(self, terrain_obs: torch.Tensor, terrain_mask: torch.Tensor) -> torch.Tensor:
        dtype = self.entity_mlp[0].weight.dtype
        device = self.entity_mlp[0].weight.device

        terrain = feature_tensor(
            terrain_obs, name="terrain", last_dim=self.layout.terrain_dim, ndim=3,
            dtype=dtype, device=device,
        )
        batch, count = terrain.shape[0], terrain.shape[1]
        mask = mask_tensor(
            terrain_mask, name="terrain_mask", batch=batch, length=count, device=device
        )
        check_padding_is_zero(terrain, mask, name="terrain")

        continuous = terrain[:, :, self.continuous_idx]
        type_embedding = self.type_projection(terrain[:, :, self.layout.terrain_type])
        encoded = self.entity_mlp(torch.cat([continuous, type_embedding], dim=-1))

        weights = mask.unsqueeze(-1).to(dtype=dtype)
        counts = mask.sum(dim=1)
        summed = (encoded * weights).sum(dim=1)
        mean = summed / counts.clamp(min=1).unsqueeze(-1).to(dtype=dtype)
        return torch.where(
            (counts > 0).unsqueeze(-1), mean, self.empty_terrain.expand(batch, self.output_dim)
        )
