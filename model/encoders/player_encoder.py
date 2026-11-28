"""Player encoder: the structured player block -> a fixed 128-dimensional vector.

Input
-----
The environment's ``player`` array, read by feature *name* through
:class:`~model.contract.FeatureLayout` (24 columns for the shipped contract):

* continuous geometry and scalars -- position relative to the active boss, the player's
  own bounding box, absolute (scaled) position, soul (``mp_norm``) and nail-art charge
  progress (``charge_norm``).  These arrive already normalised by the environment (divided by
  ``length_normalizer``/``mp_normalizer`` and clipped), so the model does **not**
  re-normalise them; it introduces no second convention.
* categorical, closed-vocabulary one-hots -- facing, movement state, nail art.
* booleans written as 0.0/1.0 -- dash, dark dash, jump, wall contact, invincibility, and
  whether the hero is mid-attack.

The three groups are processed separately, then concatenated and passed through an MLP with
a hidden layer and a ReLU, producing the 128-dimensional representation.  Categorical
fields are never fed in as scalars: each is projected by its own
:class:`~model.encoders.categorical.OneHotProjection`.

Interface::

    player_encoder(player_obs) -> Tensor[B, 128]
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig
from ..contract import FeatureLayout
from ..validation import binary_tensor, feature_tensor
from .categorical import OneHotProjection, index_buffer

__all__ = ["PlayerEncoder", "PLAYER_CATEGORY_EMBED_DIM"]

#: Internal width of each player categorical embedding.  Not part of the fixed output
#: architecture (which fixes the encoder's *output* at 128), so it is an internal constant.
PLAYER_CATEGORY_EMBED_DIM = 8


class PlayerEncoder(nn.Module):
    """Encodes the structured player observation into ``[B, config.player_dim]``."""

    def __init__(self, config: ModelConfig, layout: FeatureLayout) -> None:
        super().__init__()
        self.config = config
        self.layout = layout

        embed = PLAYER_CATEGORY_EMBED_DIM
        self.facing = OneHotProjection(layout.num_facing, embed, name="player.facing_onehot")
        self.state = OneHotProjection(
            layout.num_player_states, embed, name="player.state_onehot"
        )
        self.nail_art = OneHotProjection(
            layout.num_nail_arts, embed, name="player.nail_art_onehot"
        )

        self.register_buffer("continuous_idx", index_buffer(layout.player_continuous))
        self.register_buffer("flag_idx", index_buffer(layout.player_flags))

        input_dim = (
            len(layout.player_continuous)
            + len(layout.player_flags)
            + 3 * embed
        )
        self.input_dim = int(input_dim)
        self.output_dim = int(config.player_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, self.output_dim),
            nn.ReLU(),
            nn.Linear(self.output_dim, self.output_dim),
            nn.ReLU(),
        )

    def forward(self, player_obs: torch.Tensor) -> torch.Tensor:
        """``player_obs``: ``[B, player_dim]`` -> ``[B, config.player_dim]``."""
        player = feature_tensor(
            player_obs,
            name="player",
            last_dim=self.layout.player_dim,
            ndim=2,
            dtype=self.mlp[0].weight.dtype,
            device=self.mlp[0].weight.device,
        )
        continuous = player[:, self.continuous_idx]
        flags = binary_tensor(
            player[:, self.flag_idx],
            name="player.flags",
            expected_last_dim=len(self.layout.player_flags),
        )
        facing = self.facing(player[:, self.layout.player_facing])
        state = self.state(player[:, self.layout.player_state])
        nail_art = self.nail_art(player[:, self.layout.player_nail_art])
        return self.mlp(torch.cat([continuous, flags, facing, state, nail_art], dim=-1))
