"""Stage 5 of the state pipeline: observation construction.

Turns a :class:`~hk_rl_env.state.schema.StateEnvelope` into the fixed-shape numeric
observation described by :mod:`hk_rl_env.observation.spec`.

Responsibilities kept here, and deliberately nowhere else:

* splitting ``threats[]`` into confirmed threats and telegraphs by the producer own
  ``state`` field (``"warning"`` / ``"active"``);
* deterministic entity selection and truncation;
* padding and masks;
* normalisation and categorical encoding.

It contains no learned component and no model-specific encoder.  It is a pure function
of (canonical state, configuration).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..config import ObservationConfig
from ..state.schema import (
    BossState,
    PlayerState,
    StateEnvelope,
    TerrainState,
    ThreatState,
)
from . import geometry
from .normalization import SORT_SENTINEL, categorical, clip_value, one_hot, scaled
from .spec import ObservationSpec, THREAT_STATE_ORDER, make_spec

__all__ = ["ObservationBuilder", "BuildStats"]

LOG = logging.getLogger("hk_rl_env.observation.builder")

#: The producer threat phases.  ``warning`` is a telegraph (the mod keeps a
#: switched-off hazard visible through a boss wind-up); ``active`` is a live hazard.
WARNING_STATE = "warning"
ACTIVE_STATE = "active"


@dataclass
class BuildStats:
    """Diagnostics describing how one observation was assembled."""

    n_bosses_raw: int = 0
    n_threats_raw: int = 0
    n_terrain_raw: int = 0
    n_bosses: int = 0
    n_active_threats: int = 0
    n_warnings: int = 0
    n_terrain: int = 0
    overflow: dict[str, int] = field(default_factory=dict)
    unknown_threat_states: int = 0
    unknown_boss_fsm: int = 0
    unknown_threat_types: int = 0
    unknown_terrain_types: int = 0
    player_present: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_bosses_raw": self.n_bosses_raw,
            "n_threats_raw": self.n_threats_raw,
            "n_terrain_raw": self.n_terrain_raw,
            "n_bosses": self.n_bosses,
            "n_active_threats": self.n_active_threats,
            "n_warnings": self.n_warnings,
            "n_terrain": self.n_terrain,
            "overflow": dict(self.overflow),
            "unknown_threat_states": self.unknown_threat_states,
            "unknown_boss_fsm": self.unknown_boss_fsm,
            "unknown_threat_types": self.unknown_threat_types,
            "unknown_terrain_types": self.unknown_terrain_types,
            "player_present": self.player_present,
        }


def _sort_number(value: float | None) -> float:
    return SORT_SENTINEL if value is None or math.isnan(value) else float(value)


def _sort_label(value: str | None) -> str:
    return value or ""


def _entity_box(entity: Any) -> geometry.Box:
    return (entity.x, entity.y, entity.w, entity.h)


class ObservationBuilder:
    """Builds the fixed-shape observation for one configuration."""

    def __init__(self, config: ObservationConfig | None = None) -> None:
        self.config = config or ObservationConfig()
        self.spec: ObservationSpec = make_spec(self.config)

    # ------------------------------------------------------------------ public
    def build(self, envelope: StateEnvelope) -> tuple[dict[str, np.ndarray], BuildStats]:
        """Return ``(observation, stats)`` for one frame."""
        state = envelope.canonical
        cfg = self.config
        stats = BuildStats(
            n_bosses_raw=len(state.bosses),
            n_threats_raw=len(state.threats),
            n_terrain_raw=len(state.terrain),
        )
        # A categorical value outside its closed vocabulary lights no slot; count it so
        # the gap is visible rather than silently encoded as "nothing".
        stats.unknown_boss_fsm = sum(
            1 for b in state.bosses if b.fsm is not None and b.fsm not in cfg.boss_fsm_vocab
        )
        stats.unknown_threat_types = sum(
            1 for t in state.threats if t.type is not None and t.type not in cfg.threat_type_vocab
        )
        stats.unknown_terrain_types = sum(
            1 for t in state.terrain if t.type is not None and t.type not in cfg.terrain_type_vocab
        )

        player = state.player
        player_center = (
            player.center if (player is not None and player.has_box) else (math.nan, math.nan)
        )
        stats.player_present = bool(player is not None and player.present)

        obs: dict[str, np.ndarray] = {}

        # ------------------------------------------------------------- player
        player_row = np.zeros(self.spec.player_dim, dtype=np.float32)
        self._fill_player(player_row, player, state.primary_boss(), player_center)
        obs["player"] = player_row

        # --------------------------------------------------------------- boss
        primary = state.primary_boss()
        boss_row = np.zeros(self.spec.boss_dim, dtype=np.float32)
        if primary is not None:
            self._fill_boss(boss_row, primary, player_center)
        obs["boss"] = boss_row

        # -------------------------------------------------------------- bosses
        live_bosses = state.live_bosses
        bosses = self._select(
            live_bosses, cfg.max_bosses, key=lambda b: self._boss_key(b, player_center)
        )
        stats.n_bosses = len(bosses)
        stats.overflow["bosses"] = max(0, len(live_bosses) - len(bosses))
        obs["bosses"] = np.zeros((cfg.max_bosses, self.spec.boss_dim), dtype=np.float32)
        obs["boss_mask"] = np.zeros(cfg.max_bosses, dtype=np.int8)
        for slot, boss in enumerate(bosses):
            self._fill_boss(obs["bosses"][slot], boss, player_center)
            obs["boss_mask"][slot] = 1

        # ------------------------------------------------- threats/telegraphs
        active: list[ThreatState] = []
        warnings: list[ThreatState] = []
        for threat in state.threats:
            if threat.state == WARNING_STATE:
                warnings.append(threat)
            elif threat.state == ACTIVE_STATE:
                active.append(threat)
            else:
                # An unrecognised phase is never promoted to a confirmed threat by
                # guessing; it is kept as a threat, its state one-hot is left all-zero,
                # and the case is counted.
                stats.unknown_threat_states += 1
                active.append(threat)

        active_selected = self._select(
            active, cfg.max_threats, key=lambda t: self._threat_key(t, player_center)
        )
        warning_selected = self._select(
            warnings, cfg.max_telegraphs, key=lambda t: self._threat_key(t, player_center)
        )
        stats.n_active_threats = len(active_selected)
        stats.n_warnings = len(warning_selected)
        stats.overflow["threats"] = max(0, len(active) - len(active_selected))
        stats.overflow["telegraphs"] = max(0, len(warnings) - len(warning_selected))

        obs["threats"], obs["threat_mask"] = self._fill_threats(
            active_selected, cfg.max_threats, player_center
        )
        obs["telegraphs"], obs["telegraph_mask"] = self._fill_threats(
            warning_selected, cfg.max_telegraphs, player_center
        )

        # ------------------------------------------------------------- terrain
        terrain_selected = self._select(
            state.terrain, cfg.max_terrain, key=lambda t: self._terrain_key(t, player_center)
        )
        stats.n_terrain = len(terrain_selected)
        stats.overflow["terrain"] = max(0, len(state.terrain) - len(terrain_selected))
        obs["terrain"] = np.zeros((cfg.max_terrain, self.spec.terrain_dim), dtype=np.float32)
        obs["terrain_mask"] = np.zeros(cfg.max_terrain, dtype=np.int8)
        for slot, rect in enumerate(terrain_selected):
            self._fill_terrain(obs["terrain"][slot], rect, player, player_center)
            obs["terrain_mask"][slot] = 1

        return obs, stats

    # --------------------------------------------------------------- selection
    @staticmethod
    def _select(entities: Sequence[Any], cap: int, *, key: Callable[[Any], tuple]) -> list[Any]:
        """Deterministically choose up to ``cap`` entities.

        Ordering is by the supplied key, which is always derived from entity content
        (distance from the player, then geometry, then the label), never from the order
        the entities happened to appear in the JSON array.  Two entities with identical
        keys are interchangeable, so their relative order does not matter.
        """
        return sorted(entities, key=key)[:cap]

    @staticmethod
    def _distance_to_player(entity: Any, player_center: tuple[float, float]) -> float:
        if not entity.has_box or math.isnan(player_center[0]):
            return math.inf
        cx, cy = entity.center
        return math.hypot(cx - player_center[0], cy - player_center[1])

    def _boss_key(self, boss: BossState, player_center: tuple[float, float]) -> tuple:
        return (
            _sort_number(self._distance_to_player(boss, player_center)),
            _sort_label(boss.name),
            _sort_number(boss.x), _sort_number(boss.y),
            _sort_number(boss.w), _sort_number(boss.h),
        )

    def _threat_key(self, threat: ThreatState, player_center: tuple[float, float]) -> tuple:
        return (
            _sort_number(self._distance_to_player(threat, player_center)),
            _sort_label(threat.type),
            _sort_number(threat.x), _sort_number(threat.y),
            _sort_number(threat.w), _sort_number(threat.h),
        )

    def _terrain_key(self, rect: TerrainState, player_center: tuple[float, float]) -> tuple:
        return (
            _sort_number(self._distance_to_player(rect, player_center)),
            _sort_label(rect.type),
            _sort_number(rect.x), _sort_number(rect.y),
            _sort_number(rect.w), _sort_number(rect.h),
        )

    # ------------------------------------------------------------------ fillers
    def _fill_player(
        self,
        row: np.ndarray,
        player: PlayerState | None,
        boss: BossState | None,
        player_center: tuple[float, float],
    ) -> None:
        cfg = self.config
        spec = self.spec
        if player is None:
            return

        if boss is not None and boss.has_box and player.has_box:
            bx, by = boss.center
            dx, dy = bx - player_center[0], by - player_center[1]
            row[spec.index("player", "boss_rel_dx")] = scaled(dx, cfg.length_normalizer, cfg.position_clip)
            row[spec.index("player", "boss_rel_dy")] = scaled(dy, cfg.length_normalizer, cfg.position_clip)
            row[spec.index("player", "boss_rel_dist")] = scaled(
                math.hypot(dx, dy), cfg.length_normalizer, cfg.position_clip
            )

        row[spec.index("player", "width")] = scaled(player.w, cfg.length_normalizer, cfg.position_clip)
        row[spec.index("player", "height")] = scaled(player.h, cfg.length_normalizer, cfg.position_clip)

        facing_index = {"left": 0, "right": 1}.get((player.facing or "").lower(), -1)
        row[spec.slice("player", "facing_onehot")] = one_hot(facing_index, 2)

        state_index = {"idle": 0, "running": 1, "airborne": 2}.get((player.state or "").lower(), -1)
        row[spec.slice("player", "state_onehot")] = one_hot(state_index, 3)

        row[spec.index("player", "flag_can_dash")] = float(bool(player.can_dash))
        row[spec.index("player", "flag_can_dark_dash")] = float(bool(player.can_dark_dash))
        row[spec.index("player", "flag_can_jump")] = float(bool(player.can_jump))
        row[spec.index("player", "flag_wall_touching")] = float(bool(player.wall_touching))
        row[spec.index("player", "flag_invincible")] = float(bool(player.is_invincible))

        if player.mp is not None:
            row[spec.index("player", "mp_norm")] = clip_value(player.mp / cfg.mp_normalizer, 0.0, 1.0)

        row[spec.index("player", "flag_is_attacking")] = float(bool(player.is_attacking))
        row[spec.slice("player", "nail_art_onehot")] = categorical(
            player.nail_art_type, cfg.nail_art_vocab
        )

        row[spec.index("player", "pos_x")] = scaled(player.x, cfg.length_normalizer, cfg.position_clip)
        row[spec.index("player", "pos_y")] = scaled(player.y, cfg.length_normalizer, cfg.position_clip)
        if player.charge is not None:
            row[spec.index("player", "charge_norm")] = clip_value(player.charge, 0.0, 1.0)

    def _fill_boss(self, row: np.ndarray, boss: BossState, player_center: tuple[float, float]) -> None:
        cfg = self.config
        spec = self.spec
        if boss.has_box:
            if not math.isnan(player_center[0]):
                cx, cy = boss.center
                dx, dy = cx - player_center[0], cy - player_center[1]
                row[spec.index("boss", "rel_dx")] = scaled(dx, cfg.length_normalizer, cfg.position_clip)
                row[spec.index("boss", "rel_dy")] = scaled(dy, cfg.length_normalizer, cfg.position_clip)
                row[spec.index("boss", "rel_dist")] = scaled(
                    math.hypot(dx, dy), cfg.length_normalizer, cfg.position_clip
                )
            row[spec.index("boss", "has_boss")] = 1.0
        row[spec.index("boss", "width")] = scaled(boss.w, cfg.length_normalizer, cfg.position_clip)
        row[spec.index("boss", "height")] = scaled(boss.h, cfg.length_normalizer, cfg.position_clip)

        row[spec.slice("boss", "fsm_vocab_onehot")] = categorical(boss.fsm, cfg.boss_fsm_vocab)

    def _fill_threats(
        self,
        threats: Sequence[ThreatState],
        cap: int,
        player_center: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        spec = self.spec
        rows = np.zeros((cap, spec.threat_dim), dtype=np.float32)
        mask = np.zeros(cap, dtype=np.int8)

        for slot, threat in enumerate(threats):
            row = rows[slot]
            if threat.has_box:
                if not math.isnan(player_center[0]):
                    cx, cy = threat.center
                    dx, dy = cx - player_center[0], cy - player_center[1]
                    row[spec.index("threats", "rel_dx")] = scaled(dx, cfg.length_normalizer, cfg.position_clip)
                    row[spec.index("threats", "rel_dy")] = scaled(dy, cfg.length_normalizer, cfg.position_clip)
                    row[spec.index("threats", "rel_dist")] = scaled(
                        math.hypot(dx, dy), cfg.length_normalizer, cfg.position_clip
                    )
            row[spec.index("threats", "width")] = scaled(threat.w, cfg.length_normalizer, cfg.position_clip)
            row[spec.index("threats", "height")] = scaled(threat.h, cfg.length_normalizer, cfg.position_clip)

            if threat.angle is not None and not math.isnan(threat.angle):
                radians = math.radians(threat.angle)
                row[spec.index("threats", "angle_sin")] = math.sin(radians)
                row[spec.index("threats", "angle_cos")] = math.cos(radians)

            state_index = (
                THREAT_STATE_ORDER.index(threat.state)
                if threat.state in THREAT_STATE_ORDER
                else -1
            )
            row[spec.slice("threats", "state_onehot")] = one_hot(state_index, 2)

            row[spec.slice("threats", "type_vocab_onehot")] = categorical(
                threat.type, cfg.threat_type_vocab
            )
            mask[slot] = 1
        return rows, mask

    def _fill_terrain(
        self,
        row: np.ndarray,
        rect: TerrainState,
        player: PlayerState | None,
        player_center: tuple[float, float],
    ) -> None:
        cfg = self.config
        spec = self.spec
        box = _entity_box(rect)
        valid = geometry.is_valid_box(box)
        player_box = _entity_box(player) if player is not None and player.has_box else None
        if player_box is not None and not geometry.is_valid_box(player_box):
            player_box = None

        if valid and not math.isnan(player_center[0]):
            ndx, ndy = geometry.nearest_point_delta(box, player_center)
            row[spec.index("terrain", "nearest_dx")] = scaled(ndx, cfg.length_normalizer, cfg.position_clip)
            row[spec.index("terrain", "nearest_dy")] = scaled(ndy, cfg.length_normalizer, cfg.position_clip)
            cx, cy = rect.center
            row[spec.index("terrain", "center_dx")] = scaled(cx - player_center[0], cfg.length_normalizer, cfg.position_clip)
            row[spec.index("terrain", "center_dy")] = scaled(cy - player_center[1], cfg.length_normalizer, cfg.position_clip)
            if player_box is not None:
                row[spec.index("terrain", "edge_dist")] = scaled(
                    geometry.edge_distance(box, player_box), cfg.length_normalizer, cfg.position_clip
                )
        row[spec.index("terrain", "width")] = scaled(rect.w, cfg.length_normalizer, cfg.position_clip)
        row[spec.index("terrain", "height")] = scaled(rect.h, cfg.length_normalizer, cfg.position_clip)

        row[spec.slice("terrain", "type_vocab_onehot")] = categorical(
            rect.type, cfg.terrain_type_vocab
        )
