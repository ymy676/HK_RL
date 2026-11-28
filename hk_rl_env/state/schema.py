"""Canonical state types and schema constants.

The parser produces these types; the observation builder consumes them.  Nothing in
this module knows about files, sockets or Gym, which keeps the file-reading, parsing,
validation and observation concerns separable.

A missing or invalid field is represented as ``math.nan`` for floats, ``None`` for
strings/ints, with the corresponding bit cleared in the entity's ``validity`` bitmask.
Invalid data is never silently turned into a plausible value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

__all__ = [
    "ReaderHealth",
    "Issue",
    "PlayerState",
    "BossState",
    "ThreatState",
    "TerrainState",
    "CanonicalState",
    "StateEnvelope",
    "PLAYER_VALIDITY",
    "BOSS_VALIDITY",
    "THREAT_VALIDITY",
    "TERRAIN_VALIDITY",
    "FRAME_VALIDITY",
    "PLAYER_STATES",
    "FACING_STATES",
    "THREAT_STATES",
    "NAIL_ART_TYPES",
    "TERRAIN_ENTITY_TYPE_UNKNOWN",
    "bit",
    "bits_to_float",
    "full_validity",
]

NAN = float("nan")


def bit(index: int) -> int:
    return 1 << index


def full_validity(mapping: Mapping[str, int]) -> int:
    """OR of every bit in a validity map: "all fields present and valid".

    Used by the mock generator and by tests so a fully-populated entity never encodes
    a bitmask wider than the observation space's declared bounds.
    """
    mask = 0
    for value in mapping.values():
        mask |= value
    return mask


def bits_to_float(mask: int) -> float:
    """Encode a validity bitmask as a float.

    float32 (the observation dtype) represents every integer up to 2**24 exactly, so
    the masks used here round-trip losslessly.  Kept as a plain float so the value can
    live inside a ``spaces.Box`` array without breaking the numeric dtype contract.
    """
    return float(mask)


# --------------------------------------------------------------------- validity

#: Player field validity bits.  Bit set == the field was present and type-valid.
PLAYER_VALIDITY = {
    "x": bit(0),
    "y": bit(1),
    "w": bit(2),
    "h": bit(3),
    "can_dash": bit(4),
    "can_dark_dash": bit(5),
    "can_jump": bit(6),
    "wall_touching": bit(7),
    "mp": bit(8),
    "state": bit(9),
    "is_invincible": bit(10),
    "facing": bit(11),
    "hp": bit(12),
    "is_attacking": bit(13),
    "nail_art_type": bit(14),
    "block_present": bit(15),
    "charge": bit(16),
}

BOSS_VALIDITY = {
    "name": bit(0),
    "x": bit(1),
    "y": bit(2),
    "w": bit(3),
    "h": bit(4),
    "hp": bit(5),
    "fsm": bit(6),
    "block_present": bit(7),
}

THREAT_VALIDITY = {
    "type": bit(0),
    "x": bit(1),
    "y": bit(2),
    "w": bit(3),
    "h": bit(4),
    "angle": bit(5),
    "state": bit(6),
    "record_complete": bit(7),
}

TERRAIN_VALIDITY = {
    "type": bit(0),
    "x": bit(1),
    "y": bit(2),
    "w": bit(3),
    "h": bit(4),
    "record_complete": bit(5),
}

FRAME_VALIDITY = {
    "timestamp": bit(0),
    "frame_id": bit(1),
    "dt": bit(2),
    "player": bit(3),
    "boss": bit(4),
    "bosses": bit(5),
    "threats": bit(6),
    "terrain": bit(7),
}

#: Categorical vocabularies the producer can emit (verified against mod source).
PLAYER_STATES = ("idle", "running", "airborne")
FACING_STATES = ("left", "right")
THREAT_STATES = ("warning", "active")

#: ``player.nail_art_type`` tokens, verified against the live producer output: ``none``
#: when no nail art is being charged/held, plus the three Hollow Knight nail arts with
#: their sanitised names (``[a-z0-9_]``).
NAIL_ART_TYPES = ("none", "great_slash", "cyclone_slash", "dash_slash")

#: Sentinel for a terrain object whose ``type`` token could not be read.
TERRAIN_ENTITY_TYPE_UNKNOWN = "unknown"


class ReaderHealth(str, Enum):
    """Coarse health of a state source, surfaced in ``info`` and diagnostics."""

    OK = "ok"
    #: Target file does not exist yet (the game may not be running).
    NO_FILE = "no_file"
    #: File exists but no frame has been accepted yet.
    NO_DATA = "no_data"
    #: Last accepted frame is older than ``stale_after_s``.
    STALE = "stale"
    #: The source reported an I/O error.
    IO_ERROR = "io_error"
    #: The source was closed by the caller.
    CLOSED = "closed"


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class Issue:
    """One validation/diagnostics note about a record or a component."""

    code: str
    detail: str = ""
    severity: Severity = Severity.WARNING
    field: str | None = None
    count: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "detail": self.detail,
            "severity": self.severity.value,
            "field": self.field,
            "count": self.count,
        }


# ----------------------------------------------------------------------- state


@dataclass(frozen=True)
class PlayerState:
    """Player block.  ``validity`` is the OR of :data:`PLAYER_VALIDITY` bits."""

    x: float = NAN
    y: float = NAN
    w: float = NAN
    h: float = NAN
    can_dash: bool | None = None
    can_dark_dash: bool | None = None
    can_jump: bool | None = None
    wall_touching: bool | None = None
    mp: int | None = None
    state: str | None = None
    is_invincible: bool | None = None
    facing: str | None = None
    #: Player health (masks).  Added to the producer schema alongside ``is_attacking``
    #: and ``nail_art_type``; see docs/reward_and_episode.md.  ``None`` when the field
    #: was absent or invalid (the validity bit says which).
    hp: int | None = None
    #: True while the hero is performing a nail swing.  A *run* of consecutive ``True``
    #: frames with no ``False`` between is one attack, not several.
    is_attacking: bool | None = None
    #: The charged nail art, or ``"none"``.  A run of consecutive frames with the same
    #: non-``"none"`` value (no ``"none"`` between) is one attack.
    nail_art_type: str | None = None
    #: Normalised nail-art charge progress in ``[0, 1]`` (the producer's
    #: ``nailChargeTimer / nailChargeTime``, clipped).  ``1.0`` means a full charge is ready;
    #: ``0.0`` means the attack button is not charging an art.  This is the *wind-up*, before
    #: the art's type is chosen, so it is separate from ``nail_art_type``.
    charge: float | None = None
    validity: int = 0

    @property
    def present(self) -> bool:
        return bool(self.validity & PLAYER_VALIDITY["block_present"])

    @property
    def center(self) -> tuple[float, float]:
        if math.isnan(self.x) or math.isnan(self.y):
            return (NAN, NAN)
        w = 0.0 if math.isnan(self.w) else self.w
        h = 0.0 if math.isnan(self.h) else self.h
        return (self.x + w / 2.0, self.y + h / 2.0)

    @property
    def has_box(self) -> bool:
        return not (math.isnan(self.x) or math.isnan(self.y))

    @property
    def attacking(self) -> bool:
        """True when the hero is mid-attack by either signal.

        A nail swing (``is_attacking``) and a nail art (``nail_art_type`` other than
        ``"none"``) are both attacks.  Consecutive ``True`` frames -- or consecutive
        frames with the same nail art and no ``"none"`` between -- are a *single* attack;
        the caller detects the run boundary, not this predicate.
        """
        if self.is_attacking:
            return True
        return self.nail_art_type is not None and self.nail_art_type != "none"


@dataclass(frozen=True)
class BossState:
    """One entry of the ``bosses`` array (or the single ``boss`` block)."""

    name: str | None = None
    x: float = NAN
    y: float = NAN
    w: float = NAN
    h: float = NAN
    hp: int | None = None
    fsm: str | None = None
    validity: int = 0
    #: True for the entry derived from the single ``boss`` block.
    is_primary: bool = False

    @property
    def center(self) -> tuple[float, float]:
        if math.isnan(self.x) or math.isnan(self.y):
            return (NAN, NAN)
        w = 0.0 if math.isnan(self.w) else self.w
        h = 0.0 if math.isnan(self.h) else self.h
        return (self.x + w / 2.0, self.y + h / 2.0)

    @property
    def has_box(self) -> bool:
        return not (math.isnan(self.x) or math.isnan(self.y))

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "hp": self.hp,
            "fsm": self.fsm,
            "validity": self.validity,
            "is_primary": self.is_primary,
        }


@dataclass(frozen=True)
class ThreatState:
    """One entry of ``threats`` (either an active hazard or a warning/telegraph)."""

    type: str | None = None
    x: float = NAN
    y: float = NAN
    w: float = NAN
    h: float = NAN
    angle: float = NAN
    state: str | None = None
    validity: int = 0

    @property
    def center(self) -> tuple[float, float]:
        if math.isnan(self.x) or math.isnan(self.y):
            return (NAN, NAN)
        w = 0.0 if math.isnan(self.w) else self.w
        h = 0.0 if math.isnan(self.h) else self.h
        return (self.x + w / 2.0, self.y + h / 2.0)

    @property
    def has_box(self) -> bool:
        return not (math.isnan(self.x) or math.isnan(self.y))

    @property
    def is_warning(self) -> bool:
        return self.state == "warning"

    @property
    def is_active(self) -> bool:
        return self.state == "active"

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "angle": self.angle,
            "state": self.state,
            "validity": self.validity,
        }


@dataclass(frozen=True)
class TerrainState:
    """One entry of ``terrain`` (an axis-aligned solid rectangle)."""

    type: str | None = None
    x: float = NAN
    y: float = NAN
    w: float = NAN
    h: float = NAN
    validity: int = 0

    @property
    def center(self) -> tuple[float, float]:
        if math.isnan(self.x) or math.isnan(self.y):
            return (NAN, NAN)
        w = 0.0 if math.isnan(self.w) else self.w
        h = 0.0 if math.isnan(self.h) else self.h
        return (self.x + w / 2.0, self.y + h / 2.0)

    @property
    def has_box(self) -> bool:
        return not (math.isnan(self.x) or math.isnan(self.y))

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "validity": self.validity,
        }


#: The exact block HKRLEnvV2 writes when no boss is in the scene:
#: ``{"x":0,"y":0,"w":0,"h":0,"fsm":"none"}``.  It is always present (the block is part
#: of the producer's schema), so its coordinates must not be read as a boss at the origin.
def _is_absent_boss_sentinel(boss: BossState) -> bool:
    return (
        boss.x == 0.0
        and boss.y == 0.0
        and boss.w == 0.0
        and boss.h == 0.0
        and boss.fsm == "none"
    )


def _is_zero_box(boss: BossState) -> bool:
    """True for the producer's placeholder box at the world origin."""
    return boss.x == 0.0 and boss.y == 0.0 and boss.w == 0.0 and boss.h == 0.0


def _is_placeholder_boss(boss: BossState) -> bool:
    """A ``bosses[]`` entry that is a scene-loader placeholder, not a live boss.

    The Godhome producer emits entries named ``boss`` with a zero box and a JSON-null
    control FSM for the frames in which an arena controller exists but no fight entity
    does (for example between the phases of a multi-boss fight).  Treating one as a boss
    would light ``has_boss`` at world (0, 0) and make the boss encoder reject the frame
    because a present boss must carry an FSM state.  A real boss with a null FSM and a
    real box is *not* silently dropped: that remains a contract violation the model
    reports.
    """
    return boss.fsm is None and _is_zero_box(boss)


@dataclass(frozen=True)
class CanonicalState:
    """A validated, canonicalised frame.  This is the unit of state transfer."""

    timestamp: float | None = None
    frame_id: int | None = None
    dt: float | None = None
    player: PlayerState | None = None
    boss: BossState | None = None
    bosses: tuple[BossState, ...] = ()
    threats: tuple[ThreatState, ...] = ()
    terrain: tuple[TerrainState, ...] = ()
    validity: int = 0
    issues: tuple[Issue, ...] = ()

    #: Number of raw entity entries seen before any cap (diagnostics only).
    raw_counts: Mapping[str, int] = field(default_factory=dict)

    @property
    def has_player(self) -> bool:
        return bool(self.validity & FRAME_VALIDITY["player"])

    @property
    def live_bosses(self) -> tuple[BossState, ...]:
        """Boss entries that are real fight entities.

        This filters the producer's zero-box/null-FSM placeholder entries (see
        :func:`_is_placeholder_boss`) and entries without a usable AABB.  The raw
        ``bosses`` tuple is kept intact for diagnostics; observation, reward and episode
        logic must use this view so a placeholder is never mistaken for a boss at the
        world origin.
        """
        return tuple(b for b in self.bosses if b.has_box and not _is_placeholder_boss(b))

    @property
    def usable(self) -> bool:
        """A frame is usable when it carries a player block with a position."""
        return self.has_player and self.player is not None and self.player.has_box

    @property
    def warning_threats(self) -> tuple[ThreatState, ...]:
        return tuple(t for t in self.threats if t.is_warning)

    @property
    def active_threats(self) -> tuple[ThreatState, ...]:
        return tuple(t for t in self.threats if t.is_active)

    def primary_boss(self) -> BossState | None:
        """The primary live boss, from the structured ``bosses[]`` array when present.

        ``bosses[]`` is authoritative: each entry carries the boss's own name, hp, body
        and **control-FSM state** (``ControlState`` in HKRLEnvV2).  The singular ``boss``
        block is a compatibility view whose ``fsm`` is a *threat action label* (e.g.
        ``"Laser"``) when the threat system sees an attack -- a different, capitalized
        token space from the control states ``boss_fsm_vocab`` is enumerated over.  The
        model's boss row must carry the control state, so the array entry wins.

        The singular block is used only for frames that do not carry ``bosses[]`` (legacy
        recordings).  There, the producer's exact no-boss sentinel -- zero box at the
        origin with ``fsm == "none"`` -- is absence, not a boss: treating it as one would
        light ``has_boss`` and point the relative-distance features at world (0, 0).
        """
        live = self.live_bosses
        if live:
            return live[0]
        if (
            self.boss is not None
            and self.boss.has_box
            and self.boss.fsm is not None
            and not _is_absent_boss_sentinel(self.boss)
        ):
            return self.boss
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "frame_id": self.frame_id,
            "dt": self.dt,
            "player": None if self.player is None else self.player.__dict__.copy(),
            "boss": None if self.boss is None else self.boss.as_dict(),
            "bosses": [b.as_dict() for b in self.bosses],
            "threats": [t.as_dict() for t in self.threats],
            "terrain": [t.as_dict() for t in self.terrain],
            "validity": self.validity,
            "usable": self.usable,
            "issues": [i.as_dict() for i in self.issues],
            "raw_counts": dict(self.raw_counts),
        }


@dataclass(frozen=True)
class StateEnvelope:
    """One frame as delivered by a state source, with provenance metadata."""

    canonical: CanonicalState
    #: The raw parsed JSON object, or None when parsing failed.
    raw: Mapping[str, Any] | None = None
    #: Monotonic local time at which this frame was ingested by the reader.
    ingest_time: float = 0.0
    #: 1-based source generation; incremented when the file is truncated/replaced.
    generation: int = 1
    #: Byte offset the record started at (diagnostics).
    byte_offset: int = 0
    #: Out-of-band events that are not part of the canonical frame: mock-mode scenario
    #: signals, or the documented forward-compatible optional fields listed in
    #: :data:`hk_rl_env.state.validate.OPTIONAL_SIGNAL_FIELDS`.  Empty for the verified
    #: schema, which carries no death/victory flag of its own.
    signals: Mapping[str, Any] = field(default_factory=dict)

    @property
    def frame_id(self) -> int | None:
        return self.canonical.frame_id

    @property
    def timestamp(self) -> float | None:
        return self.canonical.timestamp

    def age_s(self, now: float | None = None) -> float:
        """Age in seconds measured against the local ingest clock.

        The producer's ``timestamp`` is ``Time.realtimeSinceStartup`` — a game-process
        clock, not a wall clock — so it cannot be compared with ``time.time()``.
        Freshness is therefore measured with the reader's own monotonic clock.
        """
        if now is None:
            import time as _time

            now = _time.monotonic()
        return max(0.0, now - self.ingest_time)
