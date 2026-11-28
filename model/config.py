"""Validated architecture configuration for the Hollow Knight actor-critic model.

The architecture is *fixed* by the task that specifies it: a structured observation is
split into a Player encoder, a Boss encoder and two independently switchable optional
encoders (Threats/Telegraphs entities, Terrain), the enabled outputs are concatenated and
passed through a Fusion MLP, and separate Actor and Critic heads read the fused vector.

Three things are configurable:

* **which optional modules exist** -- ``use_entity_encoder``, ``use_terrain_encoder`` and
  ``use_gru``.  These are independent switches and they change the architecture (the Fusion
  input width, the recurrent layer, and the set of constructed submodules), so they are part
  of a model's identity and are recorded in a checkpoint.
* **how the boss is read** -- ``use_boss_set_encoder`` (off by default) replaces the
  singular-boss encoder with one that mean-pools every live row of ``bosses``/``boss_mask``.
  A multi-boss fight needs it; the singular path is kept unchanged for existing checkpoints.
  The output stays ``[B, boss_dim]``, so the Fusion width does not change, but the modules
  and the required observation keys do, so the switch is part of a model's identity.
* **how the entity encoder pools** -- ``entity_pooling`` selects masked multi-head attention
  (the default) or a mask-aware mean fused with the context by an MLP.  It also selects
  modules, so it is part of a model's identity too; the output stays ``[B, entity_dim]``
  either way and the Fusion width does not change.
* **the observation contract** -- ``observation`` is the environment's own
  :class:`~hk_rl_env.config.ObservationConfig`.  The model derives every categorical
  vocabulary and every input feature width from it rather than duplicating them, so the
  model cannot silently drift away from the contract the environment actually emits.

The layer widths are *not* free knobs.  They are the mandated values (Player 128, Boss 128,
Entity 128, Terrain 64, Fusion 256 -> 512, GRU hidden 512, Actor/Critic hidden 128) and
:meth:`ModelConfig.validate` rejects anything else, so a typo or a well-meant experiment
cannot quietly change the architecture.  ``entity_pooling`` (how the entity encoder
aggregates its per-entity embeddings -- masked multi-head attention or an MLP),
``attention_heads`` and ``dropout`` are validated but free, subject to the attention
dimension staying divisible by the head count when attention pooling is selected.

Nothing here knows about the game, the environment's I/O, actions or rewards.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Mapping

from hk_rl_env.config import ObservationConfig

__all__ = [
    "ModelConfig",
    "ModelConfigError",
    "PLAYER_DIM",
    "BOSS_DIM",
    "ENTITY_DIM",
    "TERRAIN_DIM",
    "FUSION_HIDDEN_DIM",
    "FUSION_OUTPUT_DIM",
    "ACTOR_HIDDEN_DIM",
    "CRITIC_HIDDEN_DIM",
    "ATTENTION_HEADS",
    "ENTITY_POOLING_ATTENTION",
    "ENTITY_POOLING_MLP",
    "ENTITY_POOLING_CHOICES",
    "GRU_HIDDEN_DIM",
    "GRU_LAYERS",
    "GRU_DROPOUT",
]

#: Fixed encoder output widths (the mandated architecture).
PLAYER_DIM = 128
BOSS_DIM = 128
ENTITY_DIM = 128
TERRAIN_DIM = 64

#: Fixed Fusion MLP widths.  The output is the vector the PPO-facing GRU/heads consume.
FUSION_HIDDEN_DIM = 256
FUSION_OUTPUT_DIM = 512

#: Fixed head widths.
ACTOR_HIDDEN_DIM = 128
CRITIC_HIDDEN_DIM = 128

#: Default number of attention heads in the entity encoder.
ATTENTION_HEADS = 4

#: How the entity encoder aggregates its per-entity embeddings into one vector.
ENTITY_POOLING_ATTENTION = "attention"
ENTITY_POOLING_MLP = "mlp"
ENTITY_POOLING_CHOICES: tuple[str, ...] = (ENTITY_POOLING_ATTENTION, ENTITY_POOLING_MLP)

#: Fixed recurrent width.  Kept equal to the fusion output so both heads read one
#: 512-wide vector and their shapes do not depend on the recurrence switch.
GRU_HIDDEN_DIM = 512

#: Default recurrent depth and dropout.
GRU_LAYERS = 1
GRU_DROPOUT = 0.0

#: Widths that are part of the mandated architecture and may not be changed.
_FIXED_DIMS: dict[str, int] = {
    "player_dim": PLAYER_DIM,
    "boss_dim": BOSS_DIM,
    "entity_dim": ENTITY_DIM,
    "terrain_dim": TERRAIN_DIM,
    "fusion_hidden_dim": FUSION_HIDDEN_DIM,
    "fusion_output_dim": FUSION_OUTPUT_DIM,
    "actor_hidden_dim": ACTOR_HIDDEN_DIM,
    "critic_hidden_dim": CRITIC_HIDDEN_DIM,
    "gru_hidden_dim": GRU_HIDDEN_DIM,
}


class ModelConfigError(ValueError):
    """Raised when a :class:`ModelConfig` is internally inconsistent or off-architecture."""


@dataclass(frozen=True)
class ModelConfig:
    """The model architecture configuration.

    The field list and defaults are the architecture specification.  ``observation`` is
    the environment's observation contract, from which the encoder input widths and the
    categorical vocabularies are derived.
    """

    #: Construct and run the shared Threats/Telegraphs encoder.  One switch for both
    #: entity arrays, as specified.
    use_entity_encoder: bool = True
    #: Construct and run the Terrain encoder.  Independent of ``use_entity_encoder``.
    use_terrain_encoder: bool = True
    #: Construct and run the shared GRU between the Fusion MLP and the two heads.  With it off
    #: the model is the original frame-local actor-critic and returns no hidden state.
    use_gru: bool = True
    #: Read the whole ``bosses``/``boss_mask`` set instead of only the singular ``boss``
    #: row.  Each live boss is embedded by the same per-row path -- including the strict
    #: control-FSM validation -- and the rows are mean-pooled (permutation-invariant) into
    #: the same 128-wide boss slot.  This is the switch a multi-boss fight needs; it is off
    #: by default so existing single-boss checkpoints keep their exact architecture and
    #: parameter names.  It changes which observation keys the forward requires and which
    #: modules exist, so it is part of the model's identity.
    use_boss_set_encoder: bool = False

    # -- fixed layer widths (see _FIXED_DIMS) ------------------------------------
    player_dim: int = PLAYER_DIM
    boss_dim: int = BOSS_DIM
    entity_dim: int = ENTITY_DIM
    terrain_dim: int = TERRAIN_DIM

    fusion_hidden_dim: int = FUSION_HIDDEN_DIM
    fusion_output_dim: int = FUSION_OUTPUT_DIM

    actor_hidden_dim: int = ACTOR_HIDDEN_DIM
    critic_hidden_dim: int = CRITIC_HIDDEN_DIM

    #: Fixed recurrent width (see ``GRU_HIDDEN_DIM``).
    gru_hidden_dim: int = GRU_HIDDEN_DIM

    # -- free hyper-parameters ---------------------------------------------------
    #: How the entity encoder pools its per-entity embeddings into one vector:
    #: ``"attention"`` (context-conditioned masked multi-head attention) or ``"mlp"``
    #: (masked mean followed by a context-fused MLP projection).  It selects modules, so
    #: it is part of the model's identity.
    entity_pooling: str = ENTITY_POOLING_ATTENTION
    #: Attention heads in the entity encoder; ``entity_dim`` must divide by it.  Only used
    #: when ``entity_pooling == "attention"``.
    attention_heads: int = ATTENTION_HEADS
    #: Dropout probability used by the Fusion MLP and the entity attention.
    dropout: float = 0.1
    #: GRU depth.  The recurrent layer is a single ``nn.GRU`` with this many layers.
    gru_layers: int = GRU_LAYERS
    #: Dropout between GRU layers.  Only meaningful when ``gru_layers > 1``.
    gru_dropout: float = GRU_DROPOUT

    # -- the observation contract this model is written against -------------------
    observation: ObservationConfig = field(default_factory=ObservationConfig)

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ validation
    def validate(self) -> None:
        """Raise :class:`ModelConfigError` if the configuration is invalid.

        Checks, in order: the switches are real booleans; every width is a positive
        integer; every width that the architecture fixes has its mandated value; the entity
        pooling mode is one of :data:`ENTITY_POOLING_CHOICES`; the attention head count is
        positive (and divides ``entity_dim`` when attention pooling is selected); dropout is
        a valid probability; the GRU depth/dropout are valid; and the embedded observation
        contract is itself valid.
        """
        for name in (
            "use_entity_encoder",
            "use_terrain_encoder",
            "use_gru",
            "use_boss_set_encoder",
        ):
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise ModelConfigError(
                    f"{name} must be a bool (got {type(value).__name__}: {value!r})"
                )

        for name in _FIXED_DIMS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ModelConfigError(
                    f"{name} must be an int (got {type(value).__name__}: {value!r})"
                )
            if value < 1:
                raise ModelConfigError(f"{name} must be positive (got {value})")
            mandated = _FIXED_DIMS[name]
            if value != mandated:
                raise ModelConfigError(
                    f"{name} is fixed by the architecture at {mandated}; got {value}. "
                    "The architecture may not be changed without explicit authorisation."
                )

        if not isinstance(self.entity_pooling, str):
            raise ModelConfigError(
                "entity_pooling must be a str, one of "
                f"{list(ENTITY_POOLING_CHOICES)} (got {type(self.entity_pooling).__name__}: "
                f"{self.entity_pooling!r})"
            )
        if self.entity_pooling not in ENTITY_POOLING_CHOICES:
            raise ModelConfigError(
                f"entity_pooling must be one of {list(ENTITY_POOLING_CHOICES)} (got "
                f"{self.entity_pooling!r})"
            )

        if isinstance(self.attention_heads, bool) or not isinstance(self.attention_heads, int):
            raise ModelConfigError(
                f"attention_heads must be an int (got {type(self.attention_heads).__name__})"
            )
        if self.attention_heads < 1:
            raise ModelConfigError(f"attention_heads must be >= 1 (got {self.attention_heads})")
        # The head count only splits the entity dimension when attention pooling exists;
        # with the MLP pooler it is an unused knob, not a contradiction.
        if (
            self.entity_pooling == ENTITY_POOLING_ATTENTION
            and self.entity_dim % self.attention_heads != 0
        ):
            raise ModelConfigError(
                f"entity_dim ({self.entity_dim}) must be divisible by attention_heads "
                f"({self.attention_heads})"
            )

        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)):
            raise ModelConfigError(
                f"dropout must be a float (got {type(self.dropout).__name__})"
            )
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ModelConfigError(
                f"dropout must be in [0, 1) (got {self.dropout!r})"
            )

        if isinstance(self.gru_layers, bool) or not isinstance(self.gru_layers, int):
            raise ModelConfigError(
                f"gru_layers must be an int (got {type(self.gru_layers).__name__})"
            )
        if self.gru_layers < 1:
            raise ModelConfigError(f"gru_layers must be >= 1 (got {self.gru_layers})")

        if isinstance(self.gru_dropout, bool) or not isinstance(
            self.gru_dropout, (int, float)
        ):
            raise ModelConfigError(
                f"gru_dropout must be a float (got {type(self.gru_dropout).__name__})"
            )
        if not (0.0 <= float(self.gru_dropout) < 1.0):
            raise ModelConfigError(
                f"gru_dropout must be in [0, 1) (got {self.gru_dropout!r})"
            )
        if self.gru_layers == 1 and float(self.gru_dropout) > 0.0:
            raise ModelConfigError(
                "gru_dropout is only applied between GRU layers; with gru_layers == 1 it "
                "would be silently ignored.  Set it to 0.0 or use gru_layers > 1."
            )

        if not isinstance(self.observation, ObservationConfig):
            raise ModelConfigError(
                "observation must be an hk_rl_env.config.ObservationConfig "
                f"(got {type(self.observation).__name__})"
            )
        self.observation.validate()

    # ------------------------------------------------------------------- derived
    @property
    def fusion_input_dim(self) -> int:
        """Width of the vector fed to the Fusion MLP.

        448 with both optional encoders, 384 with entities only, 320 with terrain only and
        256 with neither.  Disabled encoders contribute nothing -- there is no placeholder.
        """
        dim = self.player_dim + self.boss_dim
        if self.use_entity_encoder:
            dim += self.entity_dim
        if self.use_terrain_encoder:
            dim += self.terrain_dim
        return dim

    @property
    def enabled_encoders(self) -> tuple[str, ...]:
        """The encoder names that are constructed and run, in fusion concatenation order."""
        names = ["player", "boss"]
        if self.use_entity_encoder:
            names.append("entity")
        if self.use_terrain_encoder:
            names.append("terrain")
        return tuple(names)

    # -------------------------------------------------------------- (de)serialise
    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe view of the configuration (tuples become lists)."""
        return _clean(dataclasses.asdict(self))

    @staticmethod
    def from_dict(data: Mapping[str, Any]) -> "ModelConfig":
        """Rebuild a configuration from :meth:`to_dict` output.

        Unknown keys are rejected, so a checkpoint written by a different model version
        fails loudly instead of being silently misread.
        """
        if not isinstance(data, Mapping):
            raise ModelConfigError(
                f"model config must be a mapping, got {type(data).__name__}"
            )
        known = {f.name for f in dataclasses.fields(ModelConfig)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ModelConfigError(f"model config has unknown key(s) {unknown}")
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key == "observation":
                kwargs[key] = _observation_from_dict(value)
            else:
                kwargs[key] = value
        return ModelConfig(**kwargs)


def _clean(value: Any) -> Any:
    """Recursively convert tuples to lists so the result is JSON-serialisable."""
    if isinstance(value, (tuple, list)):
        return [_clean(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _clean(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _observation_from_dict(data: Mapping[str, Any]) -> ObservationConfig:
    """Rebuild an :class:`ObservationConfig`, restoring its ``*_vocab`` tuples."""
    if not isinstance(data, Mapping):
        raise ModelConfigError(
            f"observation config must be a mapping, got {type(data).__name__}"
        )
    known = {f.name for f in dataclasses.fields(ObservationConfig)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ModelConfigError(f"observation config has unknown key(s) {unknown}")
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key.endswith("_vocab"):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    config = ObservationConfig(**kwargs)
    config.validate()
    return config
