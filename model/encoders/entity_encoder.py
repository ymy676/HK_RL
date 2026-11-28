"""Threats/Telegraphs encoder: a shared encoder over both entity arrays.

One switch, two arrays
----------------------
``config.use_entity_encoder`` controls this encoder for **both** threats and telegraphs.
When it is off the module is never constructed, never run, and contributes nothing to the
Fusion input -- not a zero vector, nothing.  The environment keeps collecting the arrays for
logging and replay regardless; that is not the model's business.

Retaining the source
--------------------
The producer reports hazards and wind-ups in one ``threats[]`` array, distinguished by
``state``; the environment splits them into ``threats`` (confirmed, ``state == "active"``)
and ``telegraphs`` (warning-stage, ``state == "warning"``).  The two arrays are concatenated
into one sequence here, and each entity carries **two** pieces of provenance:

* an explicit **source flag** (0.0 for a threat, 1.0 for a telegraph), derived from which
  array the row came from -- this is structural, not inferred from the data;
* the observation's ``state_onehot`` (phase: ``[warning, active]``), projected as a
  categorical field.

A telegraph is therefore never confused with a confirmed live hitbox, and an entity whose
phase token was unrecognised keeps its all-zero phase one-hot (the documented encoding) --
it is not promoted to "active".

Geometry
--------
Continuous features are the relative position, distance, body size and the angle's
``sin``/``cos``.  No velocity, time-to-impact, identity or collision semantic is invented:
the schema has none.

Pooling: one switch, two implementations
----------------------------------------
Each entity is first embedded to 128 dimensions.  ``config.entity_pooling`` then selects how
the sequence is aggregated into one ``[B, 128]`` vector -- the choice is made at
construction time, never from a frame's contents:

* ``"attention"`` (the default) -- a **single query per batch row**, projected from the
  concatenated Player and Boss representations (``context``, ``[B, 256]``), attends over the
  entity sequence with masked multi-head attention.  The attention output is the pooled
  representation.
* ``"mlp"`` -- the per-entity embeddings are combined by a **mask-aware mean** over real
  entities only, and the mean is fused with the same ``context`` by a small MLP projection
  (``Linear(128 + 256, 128) -> ReLU``).  No attention module is constructed, and
  ``attention_heads`` is not used.

Padding never contributes in either mode: attention receives the concatenated mask as its
``key_padding_mask``, and the mean multiplies padded embeddings by zero and divides by the
true count.  A row with no entities at all is given one "real" key in attention mode so the
softmax is never taken over an all-masked row (which would produce NaN), and its pooled
value -- attended or averaged -- is replaced by the learned *empty-entity* vector.  That is
done with tensor ops only -- no ``nonzero()`` and no host read -- so the encoder never
synchronises the device.  The output is always ``[B, 128]`` and always finite.

Interface::

    entity_encoder(threats_obs, telegraphs_obs, threat_mask, telegraph_mask, context)
        -> Tensor[B, 128]
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import ENTITY_POOLING_ATTENTION, ModelConfig
from ..contract import FeatureLayout
from ..validation import check_padding_is_zero, feature_tensor, mask_tensor
from .categorical import OneHotProjection, index_buffer

__all__ = ["EntityEncoder", "ENTITY_TYPE_EMBED_DIM", "ENTITY_STATE_EMBED_DIM"]

ENTITY_TYPE_EMBED_DIM = 16
ENTITY_STATE_EMBED_DIM = 8


class EntityEncoder(nn.Module):
    """Encodes threats and telegraphs into one ``[B, config.entity_dim]`` vector."""

    def __init__(self, config: ModelConfig, layout: FeatureLayout) -> None:
        super().__init__()
        self.config = config
        self.layout = layout

        self.type_projection = OneHotProjection(
            layout.num_threat_types, ENTITY_TYPE_EMBED_DIM, name="threats.type_vocab_onehot"
        )
        self.state_projection = OneHotProjection(
            layout.num_threat_states, ENTITY_STATE_EMBED_DIM, name="threats.state_onehot"
        )

        self.register_buffer("continuous_idx", index_buffer(layout.threat_continuous))

        per_entity_input = (
            len(layout.threat_continuous)
            + ENTITY_TYPE_EMBED_DIM
            + ENTITY_STATE_EMBED_DIM
            + 1  # the source flag (threat vs telegraph)
        )
        self.per_entity_input_dim = int(per_entity_input)
        self.output_dim = int(config.entity_dim)
        self.entity_mlp = nn.Sequential(
            nn.Linear(self.per_entity_input_dim, self.output_dim),
            nn.ReLU(),
            nn.Linear(self.output_dim, self.output_dim),
            nn.ReLU(),
        )

        # Context is [player ; boss] in both pooling modes; only the way it is combined
        # with the entity sequence differs.
        self.context_dim = int(config.player_dim + config.boss_dim)
        self.pooling = str(config.entity_pooling)
        if self.pooling == ENTITY_POOLING_ATTENTION:
            # Context-conditioned pooling: one query per batch row.
            self.query_projection = nn.Linear(self.context_dim, self.output_dim)
            self.attention = nn.MultiheadAttention(
                embed_dim=self.output_dim,
                num_heads=config.attention_heads,
                dropout=float(config.dropout),
                batch_first=True,
            )
        else:
            # MLP pooling: fuse the context into the mask-aware mean of the sequence.
            self.pool_projection = nn.Sequential(
                nn.Linear(self.output_dim + self.context_dim, self.output_dim),
                nn.ReLU(),
            )
        # Explicit learned representation of "this row has no entities at all".
        self.empty_entity = nn.Parameter(torch.zeros(self.output_dim))

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        threats_obs: torch.Tensor,
        telegraphs_obs: torch.Tensor,
        threat_mask: torch.Tensor,
        telegraph_mask: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        dtype = self.entity_mlp[0].weight.dtype
        device = self.entity_mlp[0].weight.device

        threats = feature_tensor(
            threats_obs, name="threats", last_dim=self.layout.threat_dim, ndim=3,
            dtype=dtype, device=device,
        )
        batch = threats.shape[0]
        telegraphs = feature_tensor(
            telegraphs_obs, name="telegraphs", last_dim=self.layout.threat_dim, ndim=3,
            batch=batch, dtype=dtype, device=device,
        )
        t_mask = mask_tensor(
            threat_mask, name="threat_mask", batch=batch, length=threats.shape[1],
            device=device,
        )
        g_mask = mask_tensor(
            telegraph_mask, name="telegraph_mask", batch=batch,
            length=telegraphs.shape[1], device=device,
        )
        check_padding_is_zero(threats, t_mask, name="threats")
        check_padding_is_zero(telegraphs, g_mask, name="telegraphs")

        if context.shape != (batch, self.context_dim):
            raise ValueError(
                f"entity encoder context must have shape ({batch}, {self.context_dim}), "
                f"got {tuple(context.shape)}"
            )
        context = context.to(dtype=dtype, device=device)

        # ---- one common sequence, keeping each entity's source -------------------
        features = torch.cat([threats, telegraphs], dim=1)
        mask = torch.cat([t_mask, g_mask], dim=1)
        source = torch.cat(
            [
                torch.zeros_like(t_mask, dtype=dtype),
                torch.ones_like(g_mask, dtype=dtype),
            ],
            dim=1,
        ).unsqueeze(-1)

        continuous = features[:, :, self.continuous_idx]
        type_onehot = features[:, :, self.layout.threat_type]
        state_onehot = features[:, :, self.layout.threat_state]
        entity_input = torch.cat(
            [
                continuous,
                source,
                self.state_projection(state_onehot),
                self.type_projection(type_onehot),
            ],
            dim=-1,
        )
        encoded = self.entity_mlp(entity_input)  # [B, S, output_dim]

        # ---- masked pooling -------------------------------------------------------
        if mask.shape[1] == 0:
            return self.empty_entity.expand(batch, self.output_dim).clone()
        if self.pooling == ENTITY_POOLING_ATTENTION:
            return self._attention_pool(encoded, mask, context)
        return self._mlp_pool(encoded, mask, context)

    # ------------------------------------------------------------------ pooling
    def _attention_pool(
        self, encoded: torch.Tensor, mask: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        """Context-conditioned multi-head attention over the entity sequence.

        No host read anywhere here: rows with no entities keep the learned empty vector by
        ``torch.where`` after the attention, and their padded key set is given one "real"
        slot so the softmax is never taken over an all-masked row (which would produce
        NaN).  The branch this replaces did both via ``nonzero()``, each of which forces a
        device synchronisation per forward.
        """
        batch = encoded.shape[0]
        pooled = self.empty_entity.expand(batch, self.output_dim)
        has_entities = mask.any(dim=1)
        fallback = torch.arange(mask.shape[1], device=mask.device) == 0
        safe_mask = mask | ((~has_entities).unsqueeze(1) & fallback.unsqueeze(0))

        query = self.query_projection(context).unsqueeze(1)
        attended, _ = self.attention(
            query, encoded, encoded, key_padding_mask=~safe_mask, need_weights=False
        )
        return torch.where(has_entities.unsqueeze(-1), attended.squeeze(1), pooled)

    def _mlp_pool(
        self, encoded: torch.Tensor, mask: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        """Mask-aware mean over real entities, fused with the context by a small MLP.

        Padded embeddings are multiplied by zero and the sum is divided by the real count,
        so the result depends on which entities are present, not on how many padding slots
        the frame carries.  Rows with no entities are replaced by the learned empty vector
        after the projection -- the projection is still evaluated for them (a fixed-shape
        tensor op, no host read) and then discarded by ``torch.where``.
        """
        batch = encoded.shape[0]
        dtype = encoded.dtype
        counts = mask.sum(dim=1)
        weights = mask.unsqueeze(-1).to(dtype=dtype)
        mean = (encoded * weights).sum(dim=1) / counts.clamp(min=1).unsqueeze(-1).to(
            dtype=dtype
        )
        pooled = self.pool_projection(torch.cat([mean, context], dim=-1))
        return torch.where(
            (counts > 0).unsqueeze(-1), pooled, self.empty_entity.expand(batch, self.output_dim)
        )
