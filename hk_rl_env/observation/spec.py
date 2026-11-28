"""The structured observation contract: feature layout, shapes, bounds and docs.

This module is the single source of truth for what the environment exposes.  Every
array is described as an ordered list of :class:`FeatureSegment` records, so the
observation space, the builder and the human-readable documentation are all derived
from one definition and cannot drift apart.

Conventions (documented once, relied on everywhere)
---------------------------------------------------
* dtype is ``float32`` for every feature array and ``int8`` for every mask.
* **Masks**: ``1`` marks a real entity, ``0`` marks padding.  Empty entity lists are
  therefore all-zero masks, which is a valid observation.
* **Geometry** is expressed *relative to the player* wherever that is meaningful.
  Offsets and lengths are divided by ``length_normalizer`` and then clipped to
  ``[-position_clip, position_clip]``.
* **Missing values** become ``0.0``.  The observation carries no separate validity or
  missing-value signal: a field that was absent looks the same as a real zero.  The
  canonical state and ``info`` still record the issues behind each frame.
* **Categorical** fields use one-hot vectors over a *closed* vocabulary, never ordinal
  integers and never a trailing "unknown" slot.  The vocabulary is configured to be the
  complete set of tokens a field can take (``threat_type_vocab``, ``terrain_type_vocab``,
  ``boss_fsm_vocab``); a value outside it lights no slot and is counted as a diagnostic.
* Entity order is deterministic and independent of JSON input order (see
  :mod:`hk_rl_env.observation.builder`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
from gymnasium import spaces

from ..config import ObservationConfig

__all__ = [
    "FeatureSegment",
    "ObservationSpec",
    "make_spec",
    "THREAT_STATE_ORDER",
    "TERRAIN_ENTITY_TYPE_UNKNOWN",
]

#: One-hot order for ``threats[].state``.  Both tokens are known, so there is no
#: unknown slot.
THREAT_STATE_ORDER = ("warning", "active")

TERRAIN_ENTITY_TYPE_UNKNOWN = "unknown"


@dataclass(frozen=True)
class FeatureSegment:
    """A contiguous run of features inside one observation array."""

    name: str
    size: int
    low: float
    high: float
    doc: str = ""
    one_hot: bool = False

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError(f"segment {self.name!r} must have size >= 1")
        if self.high < self.low:
            raise ValueError(f"segment {self.name!r} has high < low")


def _clip_bounds(clip: float) -> tuple[float, float]:
    return (-clip, clip)


def _one_hot_bounds() -> tuple[float, float]:
    return (0.0, 1.0)


def _signed_unit_bounds() -> tuple[float, float]:
    """Bounds for a sine/cosine component, which ranges over [-1, 1]."""
    return (-1.0, 1.0)


def _player_segments(cfg: ObservationConfig, clip: float) -> tuple[FeatureSegment, ...]:
    lo, hi = _clip_bounds(clip)
    unit = _one_hot_bounds()
    return (
        FeatureSegment("boss_rel_dx", 1, lo, hi,
                       "Boss centre x minus player centre x, / length_normalizer. 0 if no boss."),
        FeatureSegment("boss_rel_dy", 1, lo, hi,
                       "Boss centre y minus player centre y, / length_normalizer. 0 if no boss."),
        FeatureSegment("boss_rel_dist", 1, lo, hi,
                       "Centre-to-centre distance to the primary boss, / length_normalizer."),
        FeatureSegment("width", 1, lo, hi, "Player AABB width, / length_normalizer."),
        FeatureSegment("height", 1, lo, hi, "Player AABB height, / length_normalizer."),
        FeatureSegment("facing_onehot", 2, *unit,
                       doc="facing: [left, right].", one_hot=True),
        FeatureSegment("state_onehot", 3, *unit,
                       doc="movement state: [idle, running, airborne].", one_hot=True),
        FeatureSegment("flag_can_dash", 1, *unit, "HeroController.CanDash()."),
        FeatureSegment("flag_can_dark_dash", 1, *unit, "Shadow dash available."),
        FeatureSegment("flag_can_jump", 1, *unit, "Grounded or double jump available."),
        FeatureSegment("flag_wall_touching", 1, *unit, "Touching a wall."),
        FeatureSegment("flag_invincible", 1, *unit, "Invulnerable this frame."),
        FeatureSegment("mp_norm", 1, *unit, "PlayerData.MPCharge / mp_normalizer, clipped."),
        FeatureSegment("flag_is_attacking", 1, *unit,
                       "1.0 while the hero is performing a nail swing (player.is_attacking)."),
        FeatureSegment("nail_art_onehot", len(cfg.nail_art_vocab), *unit,
                       "Charged nail art one-hot over the configured closed vocabulary "
                       "nail_art_vocab ([none, great_slash, cyclone_slash, dash_slash]); a "
                       "value outside it lights no slot.", one_hot=True),
        FeatureSegment("pos_x", 1, lo, hi,
                       "Absolute world x of the player AABB, / length_normalizer. The world "
                       "origin is not documented, so this is a raw scaled coordinate, not a "
                       "normalised position."),
        FeatureSegment("pos_y", 1, lo, hi, "Absolute world y of the player AABB, scaled."),
        FeatureSegment("charge_norm", 1, *unit,
                       "Normalised nail-art charge progress from player.charge "
                       "(nailChargeTimer / nailChargeTime, clipped to [0, 1]); 1.0 means a "
                       "full charge is ready and 0.0 means the attack button is not charging."),
    )


def _boss_segments(cfg: ObservationConfig, clip: float) -> tuple[FeatureSegment, ...]:
    lo, hi = _clip_bounds(clip)
    unit = _one_hot_bounds()
    return (
        FeatureSegment("rel_dx", 1, lo, hi, "Boss centre x minus player centre x, scaled."),
        FeatureSegment("rel_dy", 1, lo, hi, "Boss centre y minus player centre y, scaled."),
        FeatureSegment("rel_dist", 1, lo, hi, "Centre-to-centre distance to the player, scaled."),
        FeatureSegment("width", 1, lo, hi, "Boss body AABB width, scaled."),
        FeatureSegment("height", 1, lo, hi, "Boss body AABB height, scaled."),
        FeatureSegment("has_boss", 1, *unit, "1.0 when a live boss is present in this slot."),
        FeatureSegment("fsm_vocab_onehot", len(cfg.boss_fsm_vocab), *unit,
                       "Control-FSM state name one-hot over the configured closed vocabulary "
                       "boss_fsm_vocab. The singular `boss` row carries the primary `bosses[]` "
                       "entry's control state; the singular `boss` block is used only for legacy "
                       "frames without a `bosses` array. A state outside the vocabulary lights "
                       "no slot.",
                       one_hot=True),
    )


def _threat_segments(cfg: ObservationConfig, clip: float) -> tuple[FeatureSegment, ...]:
    lo, hi = _clip_bounds(clip)
    unit = _one_hot_bounds()
    signed = _signed_unit_bounds()
    return (
        FeatureSegment("rel_dx", 1, lo, hi, "Threat centre x minus player centre x, scaled."),
        FeatureSegment("rel_dy", 1, lo, hi, "Threat centre y minus player centre y, scaled."),
        FeatureSegment("rel_dist", 1, lo, hi, "Centre-to-centre distance to the player, scaled."),
        FeatureSegment("width", 1, lo, hi, "Threat AABB width, scaled."),
        FeatureSegment("height", 1, lo, hi, "Threat AABB height, scaled."),
        FeatureSegment("angle_sin", 1, *signed,
                       "sin of the producer angle field (degrees). The producer normalises the "
                       "angle to [0, 360)."),
        FeatureSegment("angle_cos", 1, *signed, "cos of the producer angle field."),
        FeatureSegment("state_onehot", 2, *unit,
                       doc="phase: [warning, active]. 'warning' is a telegraph, not a "
                           "confirmed live hitbox.", one_hot=True),
        FeatureSegment("type_vocab_onehot", len(cfg.threat_type_vocab), *unit,
                       "Sanitised type token one-hot over the configured closed vocabulary "
                       "threat_type_vocab. A type outside the vocabulary lights no slot.",
                       one_hot=True),
    )


def _terrain_segments(cfg: ObservationConfig, clip: float) -> tuple[FeatureSegment, ...]:
    lo, hi = _clip_bounds(clip)
    unit = _one_hot_bounds()
    return (
        FeatureSegment("nearest_dx", 1, lo, hi,
                       "Nearest point of the rectangle to the player centre, minus the player "
                       "centre, x component, scaled. Clamped into the rectangle."),
        FeatureSegment("nearest_dy", 1, lo, hi, "As nearest_dx, y component."),
        FeatureSegment("center_dx", 1, lo, hi, "Rectangle centre minus player centre, x, scaled."),
        FeatureSegment("center_dy", 1, lo, hi, "Rectangle centre minus player centre, y, scaled."),
        FeatureSegment("width", 1, lo, hi, "Rectangle width, scaled."),
        FeatureSegment("height", 1, lo, hi, "Rectangle height, scaled."),
        FeatureSegment("edge_dist", 1, lo, hi,
                       "Edge-to-edge distance from the player rectangle to this rectangle "
                       "(0 when overlapping), scaled."),
        FeatureSegment("type_vocab_onehot", len(cfg.terrain_type_vocab), *unit,
                       "Sanitised terrain name one-hot over the configured closed vocabulary "
                       "terrain_type_vocab. A name outside the vocabulary lights no slot.",
                       one_hot=True),
    )


@dataclass(frozen=True)
class ObservationSpec:
    """Derived shapes, bounds and index maps for one :class:`ObservationConfig`."""

    config: ObservationConfig
    player_segments: tuple[FeatureSegment, ...]
    boss_segments: tuple[FeatureSegment, ...]
    threat_segments: tuple[FeatureSegment, ...]
    terrain_segments: tuple[FeatureSegment, ...]
    _index: Mapping[str, tuple[int, int]] = field(default_factory=dict, repr=False)

    @staticmethod
    def _size(segments: Sequence[FeatureSegment]) -> int:
        return int(sum(s.size for s in segments))

    @property
    def player_dim(self) -> int:
        return self._size(self.player_segments)

    @property
    def boss_dim(self) -> int:
        return self._size(self.boss_segments)

    @property
    def threat_dim(self) -> int:
        return self._size(self.threat_segments)

    @property
    def terrain_dim(self) -> int:
        return self._size(self.terrain_segments)

    def index(self, array: str, feature: str) -> int:
        """First index of ``feature`` inside ``array``.  Raises KeyError if absent."""
        return self._index[f"{array}.{feature}"][0]

    def slice(self, array: str, feature: str) -> slice:
        start, size = self._index[f"{array}.{feature}"]
        return slice(start, start + size)

    # ------------------------------------------------------------------ spaces
    @staticmethod
    def _box(segments: Sequence[FeatureSegment]) -> spaces.Box:
        low = np.concatenate([np.full(s.size, s.low, dtype=np.float32) for s in segments])
        high = np.concatenate([np.full(s.size, s.high, dtype=np.float32) for s in segments])
        return spaces.Box(low=low, high=high, dtype=np.float32)

    @staticmethod
    def _tiled(box: spaces.Box, rows: int) -> spaces.Box:
        return spaces.Box(low=np.tile(box.low, (rows, 1)), high=np.tile(box.high, (rows, 1)),
                          dtype=np.float32)

    def observation_space(self) -> spaces.Dict:
        """The Gymnasium observation space.  Shapes never depend on entity counts."""
        cfg = self.config
        boss_box = self._box(self.boss_segments)
        threat_box = self._box(self.threat_segments)
        terrain_box = self._box(self.terrain_segments)
        return spaces.Dict(
            {
                "player": self._box(self.player_segments),
                "boss": boss_box,
                "bosses": self._tiled(boss_box, cfg.max_bosses),
                "boss_mask": spaces.MultiBinary(cfg.max_bosses),
                "threats": self._tiled(threat_box, cfg.max_threats),
                "threat_mask": spaces.MultiBinary(cfg.max_threats),
                "telegraphs": self._tiled(threat_box, cfg.max_telegraphs),
                "telegraph_mask": spaces.MultiBinary(cfg.max_telegraphs),
                "terrain": self._tiled(terrain_box, cfg.max_terrain),
                "terrain_mask": spaces.MultiBinary(cfg.max_terrain),
            }
        )

    def empty_observation(self) -> dict[str, np.ndarray]:
        """A valid all-padding observation (zero entities, cleared masks)."""
        space = self.observation_space()
        return {key: np.zeros(sub.shape, dtype=sub.dtype) for key, sub in space.spaces.items()}

    def describe(self) -> list[dict[str, object]]:
        """Machine-readable feature documentation, one row per segment."""
        rows: list[dict[str, object]] = []
        for array, segments in (
            ("player", self.player_segments),
            ("boss", self.boss_segments),
            ("bosses", self.boss_segments),
            ("threats", self.threat_segments),
            ("telegraphs", self.threat_segments),
            ("terrain", self.terrain_segments),
        ):
            offset = 0
            for seg in segments:
                rows.append(
                    {
                        "array": array,
                        "segment": seg.name,
                        "start": offset,
                        "size": seg.size,
                        "low": seg.low,
                        "high": seg.high,
                        "one_hot": seg.one_hot,
                        "doc": seg.doc,
                    }
                )
                offset += seg.size
        return rows


def _build_index(
    groups: Iterable[tuple[str, Sequence[FeatureSegment]]],
) -> dict[str, tuple[int, int]]:
    index: dict[str, tuple[int, int]] = {}
    for array, segs in groups:
        offset = 0
        for seg in segs:
            index[f"{array}.{seg.name}"] = (offset, seg.size)
            offset += seg.size
    return index


def make_spec(config: ObservationConfig | None = None) -> ObservationSpec:
    """Build the :class:`ObservationSpec` for a configuration."""
    cfg = config or ObservationConfig()
    cfg.validate()
    clip = cfg.position_clip
    player = _player_segments(cfg, clip)
    boss = _boss_segments(cfg, clip)
    threat = _threat_segments(cfg, clip)
    terrain = _terrain_segments(cfg, clip)
    index = _build_index(
        (("player", player), ("boss", boss), ("bosses", boss),
         ("threats", threat), ("telegraphs", threat),
         ("terrain", terrain))
    )
    return ObservationSpec(
        config=cfg,
        player_segments=player,
        boss_segments=boss,
        threat_segments=threat,
        terrain_segments=terrain,
        _index=index,
    )
