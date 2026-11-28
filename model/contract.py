"""The feature layout the encoders read: which observation column is which feature.

The model does not hard-code "column 9 of ``player`` is ``mp_norm``".  It asks the
environment's own contract -- :func:`hk_rl_env.observation.spec.make_spec` -- for the index
of every feature it consumes, by name.  That is what keeps the model honest: if the
observation contract ever changes shape or order, construction fails here with a named
error instead of the model quietly reading the wrong column.

The layout is derived once, from the :class:`~hk_rl_env.config.ObservationConfig` embedded
in the :class:`~model.config.ModelConfig`, and is fixed for the life of the model.

Grouping (all indices refer to the arrays described in ``docs/observation_contract.md``)::

    player   continuous : boss_rel_dx, boss_rel_dy, boss_rel_dist, width, height,
                          pos_x, pos_y, mp_norm, charge_norm
             categorical: facing_onehot, state_onehot, nail_art_onehot
             flags      : can_dash, can_dark_dash, can_jump, wall_touching, invincible,
                          is_attacking
    boss     continuous : rel_dx, rel_dy, rel_dist, width, height
             flag       : has_boss
             categorical: fsm_vocab_onehot (the authoritative boss FSM vocabulary)
    threat   continuous : rel_dx, rel_dy, rel_dist, width, height, angle_sin, angle_cos
             categorical: state_onehot (phase: warning/active), type_vocab_onehot
    terrain  continuous : nearest_dx, nearest_dy, center_dx, center_dy, width, height,
                          edge_dist
             categorical: type_vocab_onehot
"""

from __future__ import annotations

from dataclasses import dataclass

from hk_rl_env.config import ObservationConfig
from hk_rl_env.observation.spec import ObservationSpec, make_spec

from .config import ModelConfig
from .validation import ModelInputError

__all__ = ["FeatureLayout", "ModelContractError"]


class ModelContractError(ModelInputError):
    """Raised when the observation contract lacks a feature the model requires."""


#: Feature names, grouped as the encoders consume them.  Kept as names (not indices) so
#: the spec remains the single source of truth for where each one lives.
_PLAYER_CONTINUOUS = (
    "boss_rel_dx",
    "boss_rel_dy",
    "boss_rel_dist",
    "width",
    "height",
    "pos_x",
    "pos_y",
    "mp_norm",
    "charge_norm",
)
_PLAYER_CATEGORICAL = ("facing_onehot", "state_onehot", "nail_art_onehot")
_PLAYER_FLAGS = (
    "flag_can_dash",
    "flag_can_dark_dash",
    "flag_can_jump",
    "flag_wall_touching",
    "flag_invincible",
    "flag_is_attacking",
)

_BOSS_CONTINUOUS = ("rel_dx", "rel_dy", "rel_dist", "width", "height")
_BOSS_FSM = "fsm_vocab_onehot"
_BOSS_HAS_BOSS = "has_boss"

_THREAT_CONTINUOUS = ("rel_dx", "rel_dy", "rel_dist", "width", "height", "angle_sin", "angle_cos")
_THREAT_STATE = "state_onehot"
_THREAT_TYPE = "type_vocab_onehot"

_TERRAIN_CONTINUOUS = (
    "nearest_dx",
    "nearest_dy",
    "center_dx",
    "center_dy",
    "width",
    "height",
    "edge_dist",
)
_TERRAIN_TYPE = "type_vocab_onehot"


@dataclass(frozen=True)
class FeatureLayout:
    """Resolved feature indices for one observation contract."""

    spec: ObservationSpec

    player_continuous: tuple[int, ...]
    player_facing: tuple[int, ...]
    player_state: tuple[int, ...]
    player_nail_art: tuple[int, ...]
    player_flags: tuple[int, ...]

    boss_continuous: tuple[int, ...]
    boss_has_boss: int
    boss_fsm: tuple[int, ...]

    threat_continuous: tuple[int, ...]
    threat_state: tuple[int, ...]
    threat_type: tuple[int, ...]

    terrain_continuous: tuple[int, ...]
    terrain_type: tuple[int, ...]

    # ------------------------------------------------------------------ construction
    @staticmethod
    def from_config(config: ModelConfig | None = None) -> "FeatureLayout":
        """Resolve the layout for a model configuration's observation contract."""
        cfg = config.observation if config is not None else ObservationConfig()
        return FeatureLayout.from_observation_config(cfg)

    @staticmethod
    def from_observation_config(observation: ObservationConfig) -> "FeatureLayout":
        spec = make_spec(observation)
        return FeatureLayout(
            spec=spec,
            player_continuous=_indices(spec, "player", _PLAYER_CONTINUOUS),
            player_facing=_indices(spec, "player", ("facing_onehot",)),
            player_state=_indices(spec, "player", ("state_onehot",)),
            player_nail_art=_indices(spec, "player", ("nail_art_onehot",)),
            player_flags=_indices(spec, "player", _PLAYER_FLAGS),
            boss_continuous=_indices(spec, "boss", _BOSS_CONTINUOUS),
            boss_has_boss=_index(spec, "boss", _BOSS_HAS_BOSS),
            boss_fsm=_indices(spec, "boss", (_BOSS_FSM,)),
            threat_continuous=_indices(spec, "threats", _THREAT_CONTINUOUS),
            threat_state=_indices(spec, "threats", (_THREAT_STATE,)),
            threat_type=_indices(spec, "threats", (_THREAT_TYPE,)),
            terrain_continuous=_indices(spec, "terrain", _TERRAIN_CONTINUOUS),
            terrain_type=_indices(spec, "terrain", (_TERRAIN_TYPE,)),
        )

    # --------------------------------------------------------------------- shapes
    @property
    def observation_config(self) -> ObservationConfig:
        return self.spec.config

    @property
    def fsm_vocabulary(self) -> tuple[str, ...]:
        """The authoritative boss FSM vocabulary, in index order."""
        return tuple(self.spec.config.boss_fsm_vocab)

    @property
    def player_dim(self) -> int:
        """Width of the ``player`` array (24 for the shipped contract)."""
        return self.spec.player_dim

    @property
    def boss_dim(self) -> int:
        """Width of the ``boss`` array: 7 continuous/flag columns + the FSM one-hot."""
        return self.spec.boss_dim

    @property
    def threat_dim(self) -> int:
        """Width of a ``threats``/``telegraphs`` row (17 for the shipped contract)."""
        return self.spec.threat_dim

    @property
    def terrain_dim(self) -> int:
        """Width of a ``terrain`` row (11 for the shipped contract)."""
        return self.spec.terrain_dim

    @property
    def num_fsm_categories(self) -> int:
        return len(self.boss_fsm)

    @property
    def num_threat_types(self) -> int:
        return len(self.threat_type)

    @property
    def num_threat_states(self) -> int:
        return len(self.threat_state)

    @property
    def num_terrain_types(self) -> int:
        return len(self.terrain_type)

    @property
    def num_facing(self) -> int:
        return len(self.player_facing)

    @property
    def num_player_states(self) -> int:
        return len(self.player_state)

    @property
    def num_nail_arts(self) -> int:
        return len(self.player_nail_art)


def _resolve(spec: ObservationSpec, array: str, feature: str) -> tuple[int, ...]:
    try:
        segment = spec.slice(array, feature)
    except KeyError as exc:  # pragma: no cover - defensive; the contract is tested
        raise ModelContractError(
            f"the observation contract has no feature {array}.{feature}; the model was "
            "written against docs/observation_contract.md and cannot consume this contract"
        ) from exc
    return tuple(range(segment.start, segment.stop))


def _indices(spec: ObservationSpec, array: str, features: tuple[str, ...]) -> tuple[int, ...]:
    out: list[int] = []
    for feature in features:
        out.extend(_resolve(spec, array, feature))
    return tuple(out)


def _index(spec: ObservationSpec, array: str, feature: str) -> int:
    resolved = _resolve(spec, array, feature)
    if len(resolved) != 1:
        raise ModelContractError(
            f"{array}.{feature} is expected to be a single column, got {len(resolved)}"
        )
    return resolved[0]
