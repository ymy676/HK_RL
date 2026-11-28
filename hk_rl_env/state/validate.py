"""Stage 3 of the state pipeline: validation and canonicalisation.

Turns a raw parsed mapping into a :class:`~hk_rl_env.state.schema.CanonicalState`,
recording an :class:`~hk_rl_env.state.schema.Issue` for every field that was missing,
of the wrong type, or otherwise unusable.

The governing rule (phase contract section 5.1): *never silently convert invalid data
into plausible game state*.  An unreadable number becomes ``NaN`` with its validity bit
cleared — it does not become ``0.0``.  A caller that needs a default must pick one
explicitly, and the validity bit tells it whether the value was real.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .schema import (
    BOSS_VALIDITY,
    FRAME_VALIDITY,
    PLAYER_VALIDITY,
    TERRAIN_VALIDITY,
    THREAT_VALIDITY,
    BossState,
    CanonicalState,
    Issue,
    PlayerState,
    Severity,
    TerrainState,
    ThreatState,
)

__all__ = [
    "validate_record",
    "ValidationResult",
    "DEFAULT_MAX_ENTITIES_PER_LIST",
    "OPTIONAL_SIGNAL_FIELDS",
]

NAN = float("nan")

#: Top-level keys that the *verified* producer schema does not emit, but that a future
#: mod revision or a mock/test harness may provide as explicit episode events.
#:
#: The HKRLEnvV2 state observer writes exactly ``timestamp``, ``frame_id``, ``dt``,
#: ``player``, ``boss``, ``bosses``, ``threats``, ``terrain`` (StateObserver.BuildSample),
#: so none of these are present in the current schema.  They are read only when they are
#: explicitly present and non-null -- a *missing* field is never treated as a death or
#: victory, which the phase contract forbids.
OPTIONAL_SIGNAL_FIELDS = (
    "scene",
    "player_dead",
    "boss_defeated",
    "episode_reset",
    "paused",
    "external_signal",
)

#: Safety cap on one entity list, so a corrupt or hostile file cannot make the
#: canonical state unbounded.  Far above any real frame (the mod's threat lists run in
#: the tens), so it only ever fires on malformed input.
DEFAULT_MAX_ENTITIES_PER_LIST = 4096


class ValidationResult:
    """A canonical state plus the issues found while building it."""

    __slots__ = ("state", "issues", "signals")

    def __init__(self, state: CanonicalState, issues: list[Issue],
                 signals: dict[str, Any] | None = None) -> None:
        self.state = state
        self.issues = issues
        #: Explicit out-of-band events found on the record (see OPTIONAL_SIGNAL_FIELDS).
        self.signals = signals or {}

    @property
    def usable(self) -> bool:
        return self.state.usable


# --------------------------------------------------------------- primitive getters


def _as_float(container: Mapping[str, Any], key: str, issues: list[Issue], path: str) -> tuple[float, bool]:
    if key not in container:
        issues.append(Issue("missing_field", f"{path}.{key} absent", Severity.INFO, path))
        return NAN, False
    value = container[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        issues.append(
            Issue("invalid_type", f"{path}.{key} is {type(value).__name__}, expected number",
                  Severity.WARNING, path)
        )
        return NAN, False
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        issues.append(Issue("invalid_value", f"{path}.{key} is not finite", Severity.WARNING, path))
        return NAN, False
    return number, True


def _as_int(container: Mapping[str, Any], key: str, issues: list[Issue], path: str) -> tuple[int | None, bool]:
    if key not in container:
        issues.append(Issue("missing_field", f"{path}.{key} absent", Severity.INFO, path))
        return None, False
    value = container[key]
    if isinstance(value, bool):
        issues.append(Issue("invalid_type", f"{path}.{key} is bool, expected integer", Severity.WARNING, path))
        return None, False
    if isinstance(value, int):
        return value, True
    if isinstance(value, float) and float(value).is_integer() and math.isfinite(value):
        return int(value), True
    issues.append(
        Issue("invalid_type", f"{path}.{key} is {type(value).__name__}, expected integer",
              Severity.WARNING, path)
    )
    return None, False


def _as_bool(container: Mapping[str, Any], key: str, issues: list[Issue], path: str) -> tuple[bool | None, bool]:
    if key not in container:
        issues.append(Issue("missing_field", f"{path}.{key} absent", Severity.INFO, path))
        return None, False
    value = container[key]
    if isinstance(value, bool):
        return value, True
    # JSON ``true``/``false`` always decode to bool, so an integer here means the
    # producer changed shape; accept 0/1 as a documented convenience, reject the rest.
    if isinstance(value, int) and value in (0, 1):
        return bool(value), True
    issues.append(
        Issue("invalid_type", f"{path}.{key} is {type(value).__name__}, expected boolean",
              Severity.WARNING, path)
    )
    return None, False


def _as_str(container: Mapping[str, Any], key: str, issues: list[Issue], path: str) -> tuple[str | None, bool]:
    if key not in container:
        issues.append(Issue("missing_field", f"{path}.{key} absent", Severity.INFO, path))
        return None, False
    value = container[key]
    if value is None:
        # The producer emits JSON null for ``bosses[].fsm`` when a boss has no
        # control FSM (BossStateReader.AppendBossesJson passes ControlState straight
        # to Json.Str).  That is a legitimate "no value", not a type error.
        issues.append(Issue("null_value", f"{path}.{key} is null", Severity.INFO, path))
        return None, False
    if not isinstance(value, str):
        issues.append(
            Issue("invalid_type", f"{path}.{key} is {type(value).__name__}, expected string",
                  Severity.WARNING, path)
        )
        return None, False
    return value, True


def _member(container: Mapping[str, Any], key: str, issues: list[Issue], path: str) -> Mapping[str, Any] | None:
    if key not in container:
        issues.append(Issue("missing_field", f"{path}.{key} absent", Severity.INFO, path))
        return None
    value = container[key]
    if not isinstance(value, Mapping):
        issues.append(
            Issue("invalid_type", f"{path}.{key} is {type(value).__name__}, expected object",
                  Severity.WARNING, path)
        )
        return None
    return value


def _member_list(container: Mapping[str, Any], key: str, issues: list[Issue], path: str,
                 max_entities: int) -> list[Any]:
    if key not in container:
        issues.append(Issue("missing_field", f"{path}.{key} absent", Severity.INFO, path))
        return []
    value = container[key]
    if value is None:
        # A missing list is not the same as an empty list; document it as unavailable.
        issues.append(Issue("null_value", f"{path}.{key} is null", Severity.INFO, path))
        return []
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        issues.append(
            Issue("invalid_type", f"{path}.{key} is {type(value).__name__}, expected array",
                  Severity.WARNING, path)
        )
        return []
    if len(value) > max_entities:
        issues.append(
            Issue("entity_list_truncated",
                  f"{path}.{key} has {len(value)} entries; capped at {max_entities}",
                  Severity.WARNING, path)
        )
        return list(value[:max_entities])
    return list(value)


# ------------------------------------------------------------------- entity blocks


def _validate_player(raw: Mapping[str, Any] | None, issues: list[Issue]) -> tuple[PlayerState | None, bool]:
    if raw is None:
        return None, False
    mask = PLAYER_VALIDITY["block_present"]
    x, ok = _as_float(raw, "x", issues, "player")
    mask |= PLAYER_VALIDITY["x"] if ok else 0
    y, ok = _as_float(raw, "y", issues, "player")
    mask |= PLAYER_VALIDITY["y"] if ok else 0
    w, ok = _as_float(raw, "w", issues, "player")
    mask |= PLAYER_VALIDITY["w"] if ok else 0
    h, ok = _as_float(raw, "h", issues, "player")
    mask |= PLAYER_VALIDITY["h"] if ok else 0

    can_dash, ok = _as_bool(raw, "can_dash", issues, "player")
    mask |= PLAYER_VALIDITY["can_dash"] if ok else 0
    can_dark_dash, ok = _as_bool(raw, "can_dark_dash", issues, "player")
    mask |= PLAYER_VALIDITY["can_dark_dash"] if ok else 0
    can_jump, ok = _as_bool(raw, "can_jump", issues, "player")
    mask |= PLAYER_VALIDITY["can_jump"] if ok else 0
    wall_touching, ok = _as_bool(raw, "wall_touching", issues, "player")
    mask |= PLAYER_VALIDITY["wall_touching"] if ok else 0

    mp, ok = _as_int(raw, "mp", issues, "player")
    if ok and mp is not None and mp < 0:
        issues.append(Issue("invalid_value", f"player.mp is negative ({mp})", Severity.WARNING, "player"))
        mp, ok = None, False
    mask |= PLAYER_VALIDITY["mp"] if ok else 0

    state, ok = _as_str(raw, "state", issues, "player")
    mask |= PLAYER_VALIDITY["state"] if ok else 0
    is_invincible, ok = _as_bool(raw, "is_invincible", issues, "player")
    mask |= PLAYER_VALIDITY["is_invincible"] if ok else 0
    facing, ok = _as_str(raw, "facing", issues, "player")
    mask |= PLAYER_VALIDITY["facing"] if ok else 0

    hp, ok = _as_int(raw, "hp", issues, "player")
    if ok and hp is not None and hp < 0:
        issues.append(Issue("invalid_value", f"player.hp is negative ({hp})", Severity.WARNING, "player"))
        hp, ok = None, False
    mask |= PLAYER_VALIDITY["hp"] if ok else 0

    is_attacking, ok = _as_bool(raw, "is_attacking", issues, "player")
    mask |= PLAYER_VALIDITY["is_attacking"] if ok else 0

    nail_art_type, ok = _as_str(raw, "nail_art_type", issues, "player")
    mask |= PLAYER_VALIDITY["nail_art_type"] if ok else 0

    charge, ok = _as_float(raw, "charge", issues, "player")
    if ok and charge is not None and not (0.0 <= charge <= 1.0):
        issues.append(
            Issue(
                "invalid_value",
                f"player.charge is outside [0, 1] ({charge})",
                Severity.WARNING,
                "player",
            )
        )
        charge, ok = None, False
    mask |= PLAYER_VALIDITY["charge"] if ok else 0

    player = PlayerState(
        x=x, y=y, w=w, h=h,
        can_dash=can_dash, can_dark_dash=can_dark_dash, can_jump=can_jump,
        wall_touching=wall_touching, mp=mp, state=state,
        is_invincible=is_invincible, facing=facing,
        hp=hp, is_attacking=is_attacking, nail_art_type=nail_art_type,
        charge=charge,
        validity=mask,
    )
    return player, True


def _validate_boss(raw: Mapping[str, Any], issues: list[Issue], path: str,
                   is_primary: bool) -> BossState:
    """Validate one boss block.

    The single ``boss`` block is written by ``BossStateReader.AppendJson`` and contains
    only ``x``/``y``/``w``/``h``/``fsm`` -- no ``name`` and no ``hp`` (those live in
    ``bosses[]``).  For that block the two absent keys are expected, so they are read
    without emitting a missing-field note; the validity bits still record their absence.
    """
    mask = BOSS_VALIDITY["block_present"]
    before = len(issues)
    name, ok = _as_str(raw, "name", issues, path)
    if is_primary and not ok:
        del issues[before:]          # expected absence for the single ``boss`` block
    mask |= BOSS_VALIDITY["name"] if ok else 0
    x, ok = _as_float(raw, "x", issues, path)
    mask |= BOSS_VALIDITY["x"] if ok else 0
    y, ok = _as_float(raw, "y", issues, path)
    mask |= BOSS_VALIDITY["y"] if ok else 0
    w, ok = _as_float(raw, "w", issues, path)
    mask |= BOSS_VALIDITY["w"] if ok else 0
    h, ok = _as_float(raw, "h", issues, path)
    mask |= BOSS_VALIDITY["h"] if ok else 0
    hp_mark = len(issues)
    hp, ok = _as_int(raw, "hp", issues, path)
    if is_primary and not ok:
        del issues[hp_mark:]         # the single ``boss`` block carries no hp
    if ok and hp is not None and hp < 0:
        issues.append(Issue("invalid_value", f"{path}.hp is negative ({hp})", Severity.WARNING, path))
        hp, ok = None, False
    mask |= BOSS_VALIDITY["hp"] if ok else 0
    fsm, ok = _as_str(raw, "fsm", issues, path)
    mask |= BOSS_VALIDITY["fsm"] if ok else 0

    return BossState(name=name, x=x, y=y, w=w, h=h, hp=hp, fsm=fsm,
                     validity=mask, is_primary=is_primary)


def _validate_threat(raw: Any, issues: list[Issue], index: int) -> ThreatState | None:
    path = f"threats[{index}]"
    if not isinstance(raw, Mapping):
        issues.append(
            Issue("invalid_entity", f"{path} is {type(raw).__name__}, expected object",
                  Severity.WARNING, path)
        )
        return None
    mask = THREAT_VALIDITY["record_complete"]
    type_, ok = _as_str(raw, "type", issues, path)
    mask |= THREAT_VALIDITY["type"] if ok else 0
    x, ok = _as_float(raw, "x", issues, path)
    mask |= THREAT_VALIDITY["x"] if ok else 0
    y, ok = _as_float(raw, "y", issues, path)
    mask |= THREAT_VALIDITY["y"] if ok else 0
    w, ok = _as_float(raw, "w", issues, path)
    mask |= THREAT_VALIDITY["w"] if ok else 0
    h, ok = _as_float(raw, "h", issues, path)
    mask |= THREAT_VALIDITY["h"] if ok else 0
    angle, ok = _as_float(raw, "angle", issues, path)
    mask |= THREAT_VALIDITY["angle"] if ok else 0
    state, ok = _as_str(raw, "state", issues, path)
    mask |= THREAT_VALIDITY["state"] if ok else 0
    if ok and state not in ("warning", "active"):
        # Documented: an unknown phase is reported as unknown rather than guessed.
        issues.append(Issue("unknown_category", f"{path}.state={state!r} not in (warning, active)",
                            Severity.INFO, path))
    return ThreatState(type=type_, x=x, y=y, w=w, h=h, angle=angle, state=state, validity=mask)


def _validate_terrain(raw: Any, issues: list[Issue], index: int) -> TerrainState | None:
    path = f"terrain[{index}]"
    if not isinstance(raw, Mapping):
        issues.append(
            Issue("invalid_entity", f"{path} is {type(raw).__name__}, expected object",
                  Severity.WARNING, path)
        )
        return None
    mask = TERRAIN_VALIDITY["record_complete"]
    type_, ok = _as_str(raw, "type", issues, path)
    mask |= TERRAIN_VALIDITY["type"] if ok else 0
    x, ok = _as_float(raw, "x", issues, path)
    mask |= TERRAIN_VALIDITY["x"] if ok else 0
    y, ok = _as_float(raw, "y", issues, path)
    mask |= TERRAIN_VALIDITY["y"] if ok else 0
    w, ok = _as_float(raw, "w", issues, path)
    mask |= TERRAIN_VALIDITY["w"] if ok else 0
    h, ok = _as_float(raw, "h", issues, path)
    mask |= TERRAIN_VALIDITY["h"] if ok else 0
    return TerrainState(type=type_, x=x, y=y, w=w, h=h, validity=mask)


# ---------------------------------------------------------------------- entrypoint


def validate_record(
    raw: Mapping[str, Any],
    *,
    max_entities_per_list: int = DEFAULT_MAX_ENTITIES_PER_LIST,
) -> ValidationResult:
    """Validate and canonicalise one raw record.

    Returns a :class:`ValidationResult`; it does not raise on bad content.  The caller
    decides what to do with a record whose ``state.usable`` is False.
    """
    issues: list[Issue] = []
    mask = 0

    timestamp, ok = _as_float(raw, "timestamp", issues, "frame")
    mask |= FRAME_VALIDITY["timestamp"] if ok else 0
    frame_id, ok = _as_int(raw, "frame_id", issues, "frame")
    if ok and frame_id is not None and frame_id < 0:
        issues.append(Issue("invalid_value", f"frame.frame_id is negative ({frame_id})",
                            Severity.WARNING, "frame"))
        frame_id, ok = None, False
    mask |= FRAME_VALIDITY["frame_id"] if ok else 0
    dt, ok = _as_float(raw, "dt", issues, "frame")
    if ok and dt < 0:
        issues.append(Issue("invalid_value", f"frame.dt is negative ({dt})", Severity.WARNING, "frame"))
        dt, ok = NAN, False
    mask |= FRAME_VALIDITY["dt"] if ok else 0

    player, present = _validate_player(_member(raw, "player", issues, "frame"), issues)
    mask |= FRAME_VALIDITY["player"] if present else 0

    boss_raw = _member(raw, "boss", issues, "frame")
    boss = _validate_boss(boss_raw, issues, "boss", is_primary=True) if boss_raw is not None else None
    mask |= FRAME_VALIDITY["boss"] if boss_raw is not None else 0

    bosses_raw = _member_list(raw, "bosses", issues, "frame", max_entities_per_list)
    bosses: list[BossState] = []
    for idx, item in enumerate(bosses_raw):
        if not isinstance(item, Mapping):
            issues.append(Issue("invalid_entity",
                                f"bosses[{idx}] is {type(item).__name__}, expected object",
                                Severity.WARNING, f"bosses[{idx}]"))
            continue
        bosses.append(_validate_boss(item, issues, f"bosses[{idx}]", is_primary=False))
    if "bosses" in raw:
        mask |= FRAME_VALIDITY["bosses"]

    threats_raw = _member_list(raw, "threats", issues, "frame", max_entities_per_list)
    threats = [t for t in (_validate_threat(item, issues, i) for i, item in enumerate(threats_raw))
               if t is not None]
    if "threats" in raw:
        mask |= FRAME_VALIDITY["threats"]

    terrain_raw = _member_list(raw, "terrain", issues, "frame", max_entities_per_list)
    terrain = [t for t in (_validate_terrain(item, issues, i) for i, item in enumerate(terrain_raw))
               if t is not None]
    if "terrain" in raw:
        mask |= FRAME_VALIDITY["terrain"]

    state = CanonicalState(
        timestamp=timestamp if mask & FRAME_VALIDITY["timestamp"] else None,
        frame_id=frame_id if mask & FRAME_VALIDITY["frame_id"] else None,
        dt=dt if mask & FRAME_VALIDITY["dt"] else None,
        player=player,
        boss=boss,
        bosses=tuple(bosses),
        threats=tuple(threats),
        terrain=tuple(terrain),
        validity=mask,
        issues=tuple(issues),
        raw_counts={
            "bosses": len(bosses_raw),
            "threats": len(threats_raw),
            "terrain": len(terrain_raw),
        },
    )
    signals = {
        key: raw[key]
        for key in OPTIONAL_SIGNAL_FIELDS
        if key in raw and raw[key] is not None
    }
    return ValidationResult(state, issues, signals)
