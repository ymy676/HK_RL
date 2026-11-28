"""Boss encoder: the structured boss block -> a fixed 128-dimensional vector.

Input
-----
The environment's ``boss`` array -- the **primary boss** the environment's own selection
contract already chose (:meth:`hk_rl_env.state.schema.CanonicalState.primary_boss`: the
singular ``boss`` block when it has a box, else the first ``bosses`` entry).  The default
model does not re-derive that choice and does not look at ``bosses``/``boss_mask``, so the
same boss is never encoded twice.

:class:`BossSetEncoder` is the opt-in multi-boss path
(``ModelConfig.use_boss_set_encoder``).  It applies this encoder's per-row embedding to
every live ``bosses`` row and mean-pools the masked rows into the same 128-wide slot, so a
fight whose producer names several entities separately gives the model all of their control
FSMs and positions.  The per-row FSM validation is identical in both paths.

Columns, read by name through :class:`~model.contract.FeatureLayout`:

* continuous geometry -- relative position, relative distance, body size (already scaled
  by the environment, not re-normalised here);
* ``has_boss`` -- 1.0 when a live boss is in the slot;
* ``fsm_vocab_onehot`` -- a closed-vocabulary one-hot over
  :attr:`~hk_rl_env.config.ObservationConfig.boss_fsm_vocab`.

FSM handling
------------
The FSM is the one field with a *strict* contract, because the task requires it:

* the vocabulary is the authoritative ``ObservationConfig.boss_fsm_vocab`` (see
  :mod:`model.vocabularies`), and a category's index is its position in that tuple;
* a **present** boss (``has_boss == 1``) must have **exactly one** FSM slot lit.  Zero lit
  slots means the value was missing or outside the vocabulary, and more than one lit slot
  means the vector is malformed -- both raise :class:`~model.validation.FSMValidationError`
  with the offending vector and its batch position, and neither is silently mapped onto a
  category.  There is no UNK entry and no fallback index anywhere;
* an **absent** boss (``has_boss == 0``) is a different situation from a missing value: the
  whole row must be all-zero (the contract's padding convention) and the encoder uses a
  dedicated learned *no-boss* vector.  That vector is not an FSM category and is never
  reached by an unknown FSM token -- only by ``has_boss == 0``.

Interface::

    boss_encoder(boss_obs) -> Tensor[B, 128]
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig
from ..contract import FeatureLayout
from ..validation import (
    FSMValidationError,
    ModelInputError,
    binary_tensor,
    check_padding_is_zero,
    check_value,
    feature_tensor,
    mask_tensor,
)
from ..vocabularies import FSM_VOCABULARY_SOURCE
from .categorical import index_buffer

__all__ = ["BossEncoder", "BossSetEncoder", "FSM_EMBED_DIM"]

#: Internal width of the FSM embedding.  The encoder's *output* is fixed at 128; this is an
#: internal constant.
FSM_EMBED_DIM = 32


class BossEncoder(nn.Module):
    """Encodes the primary boss observation into ``[B, config.boss_dim]``."""

    def __init__(self, config: ModelConfig, layout: FeatureLayout) -> None:
        super().__init__()
        self.config = config
        self.layout = layout
        self.fsm_vocabulary = tuple(layout.fsm_vocabulary)
        if not self.fsm_vocabulary:
            raise ValueError("the boss FSM vocabulary must not be empty")

        # An explicit embedding with a stable, validated index per category.
        self.fsm_embedding = nn.Embedding(len(self.fsm_vocabulary), FSM_EMBED_DIM)
        # Learned representation of "there is no boss in this slot".  Gated on has_boss == 0
        # only; it is never an unknown-FSM fallback.
        self.no_boss = nn.Parameter(torch.zeros(FSM_EMBED_DIM))

        self.register_buffer("continuous_idx", index_buffer(layout.boss_continuous))
        self.register_buffer("fsm_idx", index_buffer(layout.boss_fsm))
        self.register_buffer(
            "has_boss_idx", torch.tensor([layout.boss_has_boss], dtype=torch.long)
        )

        self.input_dim = int(len(layout.boss_continuous) + 1 + FSM_EMBED_DIM)
        self.output_dim = int(config.boss_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, self.output_dim),
            nn.ReLU(),
            nn.Linear(self.output_dim, self.output_dim),
            nn.ReLU(),
        )

    # ------------------------------------------------------------------ fsm lookup
    def fsm_indices(self, boss: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate a boss batch's FSM block and resolve it to stable indices.

        Returns ``(has_boss, indices)`` where ``has_boss`` is a ``[B]`` float tensor of
        0.0/1.0 and ``indices`` is a ``[B]`` long tensor whose entry is the vocabulary
        position for a present boss and ``-1`` for an absent one.

        Raises :class:`~model.validation.FSMValidationError` for a present boss whose FSM
        one-hot is missing (no slot lit) or malformed (more than one slot lit, or a value
        outside 0/1), and for a row that claims ``has_boss == 0`` while carrying non-zero
        features.
        """
        has_boss = binary_tensor(
            boss[:, self.has_boss_idx], name="boss.has_boss", expected_last_dim=1
        ).squeeze(-1)
        fsm = boss[:, self.fsm_idx]
        if fsm.shape[-1] != len(self.fsm_vocabulary):
            raise FSMValidationError(
                f"boss FSM one-hot has {fsm.shape[-1]} slots but the vocabulary "
                f"{list(self.fsm_vocabulary)} has {len(self.fsm_vocabulary)}; the model "
                "and the observation contract disagree about boss_fsm_vocab"
            )
        if boss.numel() == 0:
            return has_boss, torch.zeros(
                0, dtype=torch.long, device=boss.device
            )

        # Every value check below is deferred to the forward's validation scope, so the
        # whole pass pays one device synchronisation instead of one per check.  The error
        # messages are built only on the failure path.
        check_value(
            "boss.fsm_binary",
            lambda: ((fsm == 0) | (fsm == 1)).all(),
            lambda: self._fsm_binary_message(fsm),
            error=FSMValidationError,
        )

        present = has_boss > 0.5
        absent = ~present
        check_value(
            "boss.absent_zero",
            lambda: (boss.abs() * absent.unsqueeze(-1).to(boss.dtype)).amax() <= 0,
            lambda: self._absent_message(absent),
            error=FSMValidationError,
        )

        lit = fsm.sum(dim=-1)
        check_value(
            "boss.fsm_one_lit",
            lambda: torch.where(present, lit == 1, torch.ones_like(present)).all(),
            lambda: self._one_lit_message(fsm, present),
            error=FSMValidationError,
        )

        # Branch-free the whole way: no ``present.nonzero()`` / boolean-mask indexing,
        # each of which would also force a synchronisation.
        indices = torch.where(
            present,
            fsm.argmax(dim=-1),
            torch.full_like(present, -1, dtype=torch.long),
        )
        return has_boss, indices

    def _fsm_binary_message(self, fsm: torch.Tensor) -> str:
        bad_rows = (~((fsm == 0) | (fsm == 1)).all(dim=-1)).nonzero().flatten().tolist()
        return (
            "boss FSM one-hot must contain only 0.0/1.0 values; malformed row(s) at "
            f"batch index {bad_rows}, values {fsm[bad_rows].tolist()}"
        )

    def _absent_message(self, absent: torch.Tensor) -> str:
        idx = absent.nonzero().flatten().tolist()
        return (
            "a boss row with has_boss == 0 must be all-zero (the padding convention), "
            f"but batch index {idx} is not"
        )

    def _one_lit_message(self, fsm: torch.Tensor, present: torch.Tensor) -> str:
        present_fsm = fsm[present]
        bad = (present_fsm.sum(dim=-1) != 1).nonzero().flatten()
        positions = present.nonzero().flatten()[bad].tolist()
        return self._fsm_error_message(present_fsm, bad, positions)

    def _fsm_embedding(self, boss: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(fsm_embedding, has_boss)`` for a validated boss batch."""
        has_boss, indices = self.fsm_indices(boss)
        present = indices >= 0
        embedding = self.fsm_embedding(indices.clamp(min=0))
        embedding = torch.where(
            present.unsqueeze(-1), embedding, self.no_boss.expand_as(embedding)
        )
        return embedding, has_boss

    def _fsm_error_message(
        self, present_fsm: torch.Tensor, bad: torch.Tensor, positions: list[int]
    ) -> str:
        details: list[str] = []
        for local, batch_index in zip(bad.tolist(), positions, strict=True):
            vector = present_fsm[local]
            lit = int(vector.sum().item())
            if lit == 0:
                reason = (
                    "no slot lit: the FSM value is missing or outside the vocabulary "
                    "(the observation lights no slot for an unknown token)"
                )
            else:
                candidates = [
                    self.fsm_vocabulary[i] for i in vector.nonzero().flatten().tolist()
                ]
                reason = f"{lit} slots lit ({candidates}): the one-hot is ambiguous"
            details.append(f"batch index {batch_index}: {reason}, vector {vector.tolist()}")
        return (
            "invalid boss FSM value. " + "; ".join(details) + ". Vocabulary (index order): "
            f"{list(self.fsm_vocabulary)}. Source: {FSM_VOCABULARY_SOURCE}. "
            "The vocabulary is scene-specific and must be enumerated before training; an "
            "unknown state is never mapped onto a real one."
        )

    def embed_rows(self, boss_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed ``[B, boss_dim]`` rows, returning ``([B, config.boss_dim], has_boss)``.

        This is the shared per-boss path: it validates every row's FSM one-hot (exactly
        one slot lit for a present boss) and uses the learned no-boss vector for an
        absent one.  :class:`BossSetEncoder` calls it with the flattened boss set so the
        single-boss and multi-boss paths cannot disagree about validation.
        """
        boss = feature_tensor(
            boss_obs,
            name="boss",
            last_dim=self.layout.boss_dim,
            ndim=2,
            dtype=self.mlp[0].weight.dtype,
            device=self.mlp[0].weight.device,
        )
        embedding, has_boss = self._fsm_embedding(boss)
        continuous = boss[:, self.continuous_idx]
        return (
            self.mlp(torch.cat([continuous, has_boss.unsqueeze(-1), embedding], dim=-1)),
            has_boss,
        )

    def forward(self, boss_obs: torch.Tensor) -> torch.Tensor:
        """``boss_obs``: ``[B, boss_dim]`` -> ``[B, config.boss_dim]``."""
        return self.embed_rows(boss_obs)[0]


class BossSetEncoder(nn.Module):
    """Encodes every live boss into one ``[B, config.boss_dim]`` vector.

    The observation's ``bosses`` array is ``[B, N, boss_dim]`` with a ``boss_mask`` that
    marks real rows.  Each real row is embedded by the same per-row path as
    :class:`BossEncoder` -- including its strict control-FSM validation -- and the rows are
    aggregated with a mask-aware mean.  A mean is permutation-invariant, so the
    environment's distance-based ordering of ``bosses`` cannot make the representation
    depend on which sister is closest.  A batch row with no live boss returns a learned
    *empty boss set* vector, which is never an FSM category.

    This is an opt-in encoder (``ModelConfig.use_boss_set_encoder``); the default model
    still reads only the singular ``boss`` row, so existing checkpoints keep their exact
    architecture and parameter names.
    """

    def __init__(self, config: ModelConfig, layout: FeatureLayout) -> None:
        super().__init__()
        self.config = config
        self.layout = layout
        self.row_encoder = BossEncoder(config, layout)
        self.empty_boss = nn.Parameter(torch.zeros(int(config.boss_dim)))
        self.output_dim = int(config.boss_dim)

    def forward(self, bosses_obs: torch.Tensor, boss_mask: torch.Tensor) -> torch.Tensor:
        """``bosses_obs``: ``[B, N, boss_dim]``, ``boss_mask``: ``[B, N]`` -> ``[B, 128]``."""
        dtype = self.row_encoder.mlp[0].weight.dtype
        device = self.row_encoder.mlp[0].weight.device
        bosses = feature_tensor(
            bosses_obs,
            name="bosses",
            last_dim=self.layout.boss_dim,
            ndim=3,
            dtype=dtype,
            device=device,
        )
        batch, rows, width = bosses.shape
        expected = int(self.config.observation.max_bosses)
        if rows != expected:
            raise ModelInputError(
                f"bosses must carry {expected} rows (the observation contract's "
                f"max_bosses), got {rows}"
            )
        mask = mask_tensor(
            boss_mask, name="boss_mask", batch=batch, length=rows, device=device
        )
        check_padding_is_zero(bosses, mask, name="bosses")

        flat = bosses.reshape(batch * rows, width)
        embedded, has_boss = self.row_encoder.embed_rows(flat)
        embedded = embedded.reshape(batch, rows, self.output_dim)
        present = has_boss > 0.5
        check_value(
            "bosses.has_boss_matches_mask",
            lambda: (present.reshape(batch, rows) == mask).all(),
            lambda: (
                "bosses: a row's has_boss flag disagrees with boss_mask; the observation "
                "must set has_boss only on rows the mask marks as real"
            ),
            error=FSMValidationError,
        )

        weights = mask.unsqueeze(-1).to(embedded.dtype)
        count = mask.sum(dim=-1)
        pooled = (embedded * weights).sum(dim=1) / count.clamp(min=1).unsqueeze(-1).to(
            embedded.dtype
        )
        empty = self.empty_boss.to(embedded.dtype).expand(batch, -1)
        return torch.where((count > 0).unsqueeze(-1), pooled, empty)

