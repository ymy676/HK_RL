"""The Hollow Knight actor-critic model.

    structured observation
        -> Player encoder + Boss encoder [+ Entity encoder] [+ Terrain encoder]
        -> concatenation (enabled encoders only, in that order)
        -> Fusion MLP
        -> shared GRU (when ``use_gru`` is on) -> hidden state
        -> Actor head -> action logits
        -> Critic head -> state value

The two optional encoders are switched independently, but always *at construction time*:
``use_entity_encoder`` and ``use_terrain_encoder`` decide which modules exist, what the
Fusion input width is and which observation keys the forward pass requires.  ``use_gru``
independently adds a single shared GRU between the Fusion MLP and the two heads.  The boss
slot has its own representation switch: ``use_boss_set_encoder`` (off by default) replaces
the singular ``boss`` row with a masked mean over every live ``bosses`` row, so a fight with
several simultaneously present bosses does not hide all but the producer's primary.  Nothing
about the architecture is ever decided from the contents of a frame, and no configuration is
switched at runtime.

Time
----
With ``use_gru`` on, the model accepts either one frame (``[B, ...]`` arrays) or a sequence
(``[B, T, ...]`` arrays).  A single frame is a sequence of length one whose hidden state is
supplied by the caller (or zeros).  The hidden state is ``nn.GRU``'s ``[layers, batch,
hidden]`` tensor; it is never stored on the module, so concurrent callers each carry their
own.  A sequence input is flattened to ``[B*T, ...]`` before the existing encoders run and
reshaped back afterwards, so the encoders and their validation are unchanged.

Action output
-------------
The environment's action space is :class:`gymnasium.spaces.MultiBinary` over the slots in
:data:`hk_rl_env.action.spec.ACTION_BUTTONS` -- the eight independent button keys plus the
``noop`` mask -- so ``num_actions`` is 9 and the actor head emits **nine independent
logits**, one per slot, not a categorical distribution over a hand-written action table
(there is no such table).  The model returns raw logits and applies no activation: a future
PPO policy turns them into Bernoulli probabilities for the nine slots and samples each
independently.  The head does not know that bit 8 masks the rest; that rule is applied when
the action is resolved.

Scope
-----
This class is the network only.  It knows nothing about the game, sockets, action
execution, rewards, episode lifecycle or optimisation, and it never launches Hollow Knight.

Interface::

    action_logits, state_value, hidden = model(obs, hidden=None)

    # one frame:  action_logits [B, num_actions], state_value [B, 1]
    # a sequence: action_logits [B, T, num_actions], state_value [B, T, 1]
    # hidden:     [layers, B, hidden] from nn.GRU, or None when ``use_gru`` is off
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from hk_rl_env.action.spec import ACTION_DIM

from .config import ModelConfig
from .contract import FeatureLayout
from .encoders.boss_encoder import BossEncoder, BossSetEncoder
from .encoders.entity_encoder import EntityEncoder
from .encoders.player_encoder import PlayerEncoder
from .encoders.terrain_encoder import TerrainEncoder
from .fusion import FusionMLP
from .validation import (
    ModelInputError,
    require_keys,
    require_mapping,
    validation_scope,
)

__all__ = ["HollowKnightActorCritic"]


class HollowKnightActorCritic(nn.Module):
    """Structured-observation actor-critic for Hollow Knight.

    Parameters
    ----------
    config:
        A :class:`~model.config.ModelConfig`.  Defaults to the shipped configuration.
    num_actions:
        Number of independent binary action slots.  Defaults to the environment's
        ``ACTION_DIM`` (9: eight keys plus the ``noop`` mask).  It is the width of the actor
        head, not an action table.
    """

    def __init__(self, config: ModelConfig | None = None, num_actions: int | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else ModelConfig()
        self.config.validate()
        self.layout = FeatureLayout.from_config(self.config)

        if num_actions is None:
            num_actions = ACTION_DIM
        if isinstance(num_actions, bool) or not isinstance(num_actions, int):
            raise ModelInputError(
                f"num_actions must be an int, got {type(num_actions).__name__}"
            )
        if num_actions < 1:
            raise ModelInputError(f"num_actions must be >= 1, got {num_actions}")
        self.num_actions = int(num_actions)

        # ---- always-present encoders ------------------------------------------
        self.player_encoder = PlayerEncoder(self.config, self.layout)
        if self.config.use_boss_set_encoder:
            self.boss_encoder = BossSetEncoder(self.config, self.layout)
        else:
            self.boss_encoder = BossEncoder(self.config, self.layout)

        # ---- optional encoders: constructed only when enabled ------------------
        if self.config.use_entity_encoder:
            self.entity_encoder = EntityEncoder(self.config, self.layout)
        if self.config.use_terrain_encoder:
            self.terrain_encoder = TerrainEncoder(self.config, self.layout)

        # ---- fusion and heads --------------------------------------------------
        self.fusion_input_dim = int(self.config.fusion_input_dim)
        self.fusion = FusionMLP(
            input_dim=self.fusion_input_dim,
            hidden_dim=self.config.fusion_hidden_dim,
            output_dim=self.config.fusion_output_dim,
            dropout=float(self.config.dropout),
        )
        fused_dim = int(self.config.fusion_output_dim)
        self.use_gru = bool(self.config.use_gru)
        if self.use_gru:
            self.gru = nn.GRU(
                input_size=fused_dim,
                hidden_size=int(self.config.gru_hidden_dim),
                num_layers=int(self.config.gru_layers),
                batch_first=True,
                # PyTorch ignores dropout with one layer, so keep it at zero there rather
                # than relying on a warning.
                dropout=(
                    float(self.config.gru_dropout)
                    if int(self.config.gru_layers) > 1
                    else 0.0
                ),
            )
            head_dim = int(self.config.gru_hidden_dim)
        else:
            head_dim = fused_dim
        self.actor = nn.Sequential(
            nn.Linear(head_dim, self.config.actor_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.config.actor_hidden_dim, self.num_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(head_dim, self.config.critic_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.config.critic_hidden_dim, 1),
        )

    # ------------------------------------------------------------------ helpers
    @property
    def fsm_vocabulary(self) -> tuple[str, ...]:
        return tuple(self.layout.fsm_vocabulary)

    @property
    def enabled_encoders(self) -> tuple[str, ...]:
        return self.config.enabled_encoders

    def required_keys(self) -> tuple[str, ...]:
        """The observation keys this configuration's forward pass requires.

        Disabled encoders' keys are *not* here: when the entity or terrain encoder is off,
        its arrays and masks are not needed, and the environment may still carry them for
        logging without the model looking at them.
        """
        keys = ["player"]
        if self.config.use_boss_set_encoder:
            keys += ["bosses", "boss_mask"]
        else:
            keys += ["boss"]
        if self.config.use_entity_encoder:
            keys += ["threats", "telegraphs", "threat_mask", "telegraph_mask"]
        if self.config.use_terrain_encoder:
            keys += ["terrain", "terrain_mask"]
        return tuple(keys)

    # ------------------------------------------------------------------ recurrence
    @property
    def is_recurrent(self) -> bool:
        """True when this model was constructed with the shared GRU."""
        return self.use_gru

    def initial_hidden(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor | None:
        """The zero hidden state for a batch, or ``None`` when the model is not recurrent.

        Callers carry this tensor between steps; the model never stores it.  ``device``
        defaults to the model's current parameter device.
        """
        if not self.use_gru:
            return None
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 0:
            raise ModelInputError(
                f"batch_size must be a non-negative int, got {batch_size!r}"
            )
        if device is None:
            device = next(self.parameters()).device
        return torch.zeros(
            int(self.config.gru_layers),
            int(batch_size),
            int(self.config.gru_hidden_dim),
            dtype=dtype,
            device=device,
        )

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        obs: Mapping[str, Any],
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``obs``: a mapping of arrays (Gymnasium ``Dict`` observation).

        Arrays may be one frame (``[B, ...]``) or a sequence (``[B, T, ...]``).  Returns
        ``(action_logits, state_value, hidden_out)``.  For one frame the first two are
        ``[B, num_actions]`` and ``[B, 1]``; for a sequence they are ``[B, T, num_actions]``
        and ``[B, T, 1]``.  ``hidden_out`` is ``[layers, B, hidden]`` when the model is
        recurrent and ``None`` otherwise.

        The input contract is validated before this method returns: shape and dtype
        checks raise immediately, and the value checks the encoders register are flushed
        once by the validation scope, so the whole pass costs a single device
        synchronisation instead of one per field.
        """
        obs = require_mapping(obs)
        require_keys(obs, self.required_keys(), context=self._context_description())
        with validation_scope() as scope:
            result = self._forward(obs, hidden)
            scope.raise_if_invalid()
        return result

    def _forward(
        self,
        obs: Mapping[str, Any],
        hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        sequence, batch, time = self._sequence_layout(obs)
        flat = self._flatten_time(obs, batch, time) if sequence else obs

        player = self.player_encoder(flat["player"])
        if self.config.use_boss_set_encoder:
            boss = self.boss_encoder(flat["bosses"], flat["boss_mask"])
        else:
            boss = self.boss_encoder(flat["boss"])
        flat_batch = player.shape[0]
        self._check_batch("boss", boss, flat_batch)

        parts = [player, boss]

        if self.config.use_entity_encoder:
            entity = self.entity_encoder(
                flat["threats"],
                flat["telegraphs"],
                flat["threat_mask"],
                flat["telegraph_mask"],
                torch.cat([player, boss], dim=-1),
            )
            self._check_batch("entity", entity, flat_batch)
            parts.append(entity)

        if self.config.use_terrain_encoder:
            terrain = self.terrain_encoder(flat["terrain"], flat["terrain_mask"])
            self._check_batch("terrain", terrain, flat_batch)
            parts.append(terrain)

        fused = self.fusion(torch.cat(parts, dim=-1))
        if fused.shape != (flat_batch, self.config.fusion_output_dim):
            raise ModelInputError(
                f"fusion output has shape {tuple(fused.shape)}, expected "
                f"({flat_batch}, {self.config.fusion_output_dim})"
            )

        if self.use_gru:
            hidden_in = self._prepare_hidden(hidden, batch, fused.device, fused.dtype)
            gru_out, hidden_out = self.gru(
                fused.reshape(batch, time, -1), hidden_in
            )
            head_input = gru_out.reshape(flat_batch, -1)
        else:
            if hidden is not None:
                raise ModelInputError(
                    "a hidden state was provided but use_gru is False; this model has no "
                    "recurrent state to continue"
                )
            head_input = fused
            hidden_out = None

        action_logits = self.actor(head_input)
        state_value = self.critic(head_input)
        if sequence:
            action_logits = action_logits.reshape(batch, time, -1)
            state_value = state_value.reshape(batch, time, 1)
        return action_logits, state_value, hidden_out

    # ------------------------------------------------------------------ time shape
    def _sequence_layout(self, obs: Mapping[str, Any]) -> tuple[bool, int, int]:
        """``(is_sequence, batch, time)`` from the player array's rank."""
        player = obs["player"]
        ndim = getattr(player, "ndim", None)
        shape = getattr(player, "shape", None)
        if ndim == 2:
            return False, int(shape[0]), 1
        if ndim == 3:
            return True, int(shape[0]), int(shape[1])
        raise ModelInputError(
            "player must have 2 dimensions [batch, features] for one frame or 3 dimensions "
            f"[batch, time, features] for a sequence, got shape {shape}"
        )

    def _flatten_time(
        self, obs: Mapping[str, Any], batch: int, time: int
    ) -> dict[str, Any]:
        """Flatten ``[B, T, ...]`` required arrays to ``[B*T, ...]`` for the encoders.

        Every required key must share the same leading ``(batch, time)``.  Keys this
        configuration does not consume are passed through untouched.
        """
        flat: dict[str, Any] = {}
        for key in self.required_keys():
            value = obs[key]
            ndim = getattr(value, "ndim", None)
            shape = getattr(value, "shape", None)
            if ndim is None or ndim < 3:
                raise ModelInputError(
                    f"{key} must have a time dimension [batch, time, ...] when the "
                    f"observation is a sequence, got shape {shape}"
                )
            if tuple(shape[:2]) != (batch, time):
                raise ModelInputError(
                    f"{key} has leading shape {tuple(shape[:2])}, expected "
                    f"({batch}, {time}); every observation array in one sequence must share "
                    "one batch and time dimension"
                )
            flat[key] = value.reshape(batch * time, *shape[2:])
        for key, value in obs.items():
            if key not in flat:
                flat[key] = value
        return flat

    def _prepare_hidden(
        self,
        hidden: torch.Tensor | None,
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if hidden is None:
            return self.initial_hidden(batch, device=device, dtype=dtype)
        if not isinstance(hidden, torch.Tensor):
            raise ModelInputError(
                f"hidden must be a torch.Tensor or None, got {type(hidden).__name__}"
            )
        expected = (
            int(self.config.gru_layers),
            int(batch),
            int(self.config.gru_hidden_dim),
        )
        if tuple(hidden.shape) != expected:
            raise ModelInputError(
                f"hidden must have shape {expected} [layers, batch, hidden], got "
                f"{tuple(hidden.shape)}"
            )
        return hidden.to(device=device, dtype=dtype)

    def _check_batch(self, name: str, tensor: torch.Tensor, batch: int) -> None:
        if tensor.shape[0] != batch:
            raise ModelInputError(
                f"{name} produced batch size {tensor.shape[0]}, expected {batch}; every "
                "observation array in one forward pass must share one batch dimension"
            )

    def _context_description(self) -> str:
        encoders = ", ".join(self.enabled_encoders)
        pooling = (
            f"entity_pooling={self.config.entity_pooling}, "
            if self.config.use_entity_encoder
            else ""
        )
        return (
            f"enabled encoders [{encoders}] "
            f"(use_entity_encoder={self.config.use_entity_encoder}, "
            f"use_terrain_encoder={self.config.use_terrain_encoder}, "
            f"{pooling}use_gru={self.config.use_gru})"
        )

    # -------------------------------------------------------------- introspection
    def architecture_summary(self) -> dict[str, Any]:
        """A JSON-safe description of the constructed architecture (for logs/checkpoints)."""
        return {
            "enabled_encoders": list(self.enabled_encoders),
            "use_entity_encoder": self.config.use_entity_encoder,
            "use_terrain_encoder": self.config.use_terrain_encoder,
            "player_dim": self.config.player_dim,
            "boss_dim": self.config.boss_dim,
            "entity_dim": self.config.entity_dim if self.config.use_entity_encoder else None,
            "entity_pooling": (
                self.config.entity_pooling if self.config.use_entity_encoder else None
            ),
            "terrain_dim": self.config.terrain_dim if self.config.use_terrain_encoder else None,
            "fusion_input_dim": self.fusion_input_dim,
            "fusion_output_dim": self.config.fusion_output_dim,
            "use_gru": self.use_gru,
            "gru_hidden_dim": int(self.config.gru_hidden_dim) if self.use_gru else None,
            "gru_layers": int(self.config.gru_layers) if self.use_gru else None,
            "gru_dropout": float(self.config.gru_dropout) if self.use_gru else None,
            "num_actions": self.num_actions,
            "attention_heads": self.config.attention_heads,
            "dropout": float(self.config.dropout),
            "fsm_vocabulary": list(self.fsm_vocabulary),
            "parameter_count": sum(p.numel() for p in self.parameters()),
        }
