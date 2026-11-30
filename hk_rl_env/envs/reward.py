"""Reward calculation -- the reward manager.

Every component is separately weighted in :class:`~hk_rl_env.config.RewardConfig` and
separately reported in ``info['reward']``, both *raw* and *weighted*, so the total is
always decomposable and no single shaping term can hide behind the others.

Inputs, and what the schema actually supports
---------------------------------------------
The producer writes ``timestamp``, ``frame_id``, ``dt``, ``player``, ``boss``,
``bosses``, ``threats``, ``terrain``.  The player block now carries ``hp`` (masks),
``is_attacking`` and ``nail_art_type``; the boss blocks carry ``hp``.  From that:

* **Boss HP is present** (``bosses[].hp``), so damage dealt is measurable and primary.
* **Player HP is present** (``player.hp``), so damage taken is measurable.
* **Distances are derivable** from the player and boss rectangles, so potential-based
  approach shaping (and an optional preferred-distance band) are available.
* **Attacks are observable** (``player.is_attacking`` and ``player.nail_art_type``) and
  spells spend soul (``player.mp``), so a whiff -- an attack or spell that lands no
  damage -- is detectable from *verifiable events* rather than from a single-frame guess.

A whiff is never inferred from one frame.  It is charged only when an attack run or a
soul-spending spell is observed **and** no boss-damage event follows within
``whiff_window_steps`` steps.  That is an event correlation, not a heuristic on a lone
observation.

Boss identity is matched by the producer's sanitised ``bosses[].name``.  That is a
heuristic, not a guarantee: two bosses sharing a name (the Mantis Lords do) collapse into
one accounting bucket, and their HP deltas are aggregated.  A delta is only counted when
both frames reported an HP for that bucket, so a bucket appearing or disappearing never
manufactures a damage event.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..action.spec import is_attack_like
from ..config import ActionConfig, RewardConfig
from ..state.schema import CanonicalState, PlayerState

__all__ = ["RewardBreakdown", "RewardCalculator", "RewardManager", "WEIGHTED_TERMS"]

LOG = logging.getLogger("hk_rl_env.envs.reward")

#: Bucket used for the single ``boss`` block when ``bosses[]`` carries no entry.
PRIMARY_BOSS_KEY = "__primary_boss__"

#: The weighted reward terms, in report order.  ``RewardBreakdown.total`` is their sum and
#: every other field (raw values, diagnostics) sits outside the total on purpose.
WEIGHTED_TERMS: tuple[str, ...] = (
    "damage_dealt",
    "damage_taken",
    "boss_defeat",
    "distance_shaping",
    "distance_band",
    "whiffed_attack",
    "whiffed_spell",
    "step_penalty",
    "noop_reward",
    "state_timeout_penalty",
    "action_failure_penalty",
    "action_penalty",
)


@dataclass
class RewardBreakdown:
    """The individual reward terms, their raw values, and their weighted sum."""

    # --- weighted terms (these sum to ``total``) --------------------------------
    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    boss_defeat: float = 0.0
    distance_shaping: float = 0.0
    distance_band: float = 0.0
    whiffed_attack: float = 0.0
    whiffed_spell: float = 0.0
    step_penalty: float = 0.0
    noop_reward: float = 0.0
    state_timeout_penalty: float = 0.0
    action_failure_penalty: float = 0.0
    action_penalty: float = 0.0

    # --- diagnostics / raw inputs (never part of ``total``) ---------------------
    #: Raw value behind each weighted term (HP points, whiff counts, distance delta...).
    raw: dict[str, float] = field(default_factory=dict)
    #: True when no component could be computed because there was no previous frame.
    first_step: bool = False
    #: Per-bucket boss HP deltas, for diagnostics.
    hp_deltas: dict[str, int] = field(default_factory=dict)
    #: Boss buckets that reached zero HP and then disappeared.
    defeated_bosses: tuple[str, ...] = ()
    #: Masks of player HP lost this step.
    player_hp_lost: int = 0
    #: Whiff counts by kind: ``{"attack": n, "spell": m}``.
    whiffs: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> float:
        return sum(getattr(self, name) for name in WEIGHTED_TERMS)

    def weighted(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in WEIGHTED_TERMS}

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.weighted())
        out["total"] = self.total
        out["first_step"] = self.first_step
        out["hp_deltas"] = dict(self.hp_deltas)
        out["defeated_bosses"] = list(self.defeated_bosses)
        out["player_hp_lost"] = self.player_hp_lost
        out["whiffs"] = dict(self.whiffs)
        out["raw"] = dict(self.raw)
        return out

    def as_record(self, prefix: str = "reward/") -> dict[str, float]:
        """A flat ``{name: value}`` mapping of raw, weighted and total, for logging.

        Every term appears twice -- ``<prefix><term>`` (weighted) and
        ``<prefix>raw/<term>`` (raw) -- plus ``<prefix>total``, so a metrics logger can
        stream both the shaped value and the underlying quantity to TensorBoard or a log.
        """
        record: dict[str, float] = {}
        for name in WEIGHTED_TERMS:
            record[f"{prefix}{name}"] = float(getattr(self, name))
            record[f"{prefix}raw/{name}"] = float(self.raw.get(name, 0.0))
        record[f"{prefix}total"] = float(self.total)
        return record


# --------------------------------------------------------------------------- helpers


def boss_hp_buckets(state: CanonicalState | None) -> dict[str, int]:
    """Map boss identity buckets to their reported HP.

    Uses the live ``bosses[]`` entries.  Falls back to the single ``boss`` block only when
    that array is empty *and* the block carries an HP, so a frame with no boss list does
    not silently look like "the boss vanished".

    A bucket is the **sum** of the HP of every live boss sharing that sanitised name.
    The producer has no entity id, so a name is the only identity the schema offers.
    Summing measures damage dealt to any member of the group; the earlier ``max`` rule
    measured only the highest-HP member, so a low-HP sibling could hide every hit landed
    on it.  :func:`boss_hp_bucket_counts` reports the group size, which lets the reward
    skip a delta on a frame where a member appeared or left (the HP sum would otherwise
    move without a hit).
    """
    if state is None:
        return {}
    buckets: dict[str, int] = {}
    for boss in state.live_bosses:
        if boss.hp is None:
            continue
        key = boss.name or PRIMARY_BOSS_KEY
        buckets[key] = buckets.get(key, 0) + boss.hp
    primary = state.primary_boss() if not buckets else None
    if primary is not None and primary.hp is not None:
        buckets[PRIMARY_BOSS_KEY] = primary.hp
    return buckets


def boss_hp_bucket_counts(state: CanonicalState | None) -> dict[str, int]:
    """Number of live bosses behind each :func:`boss_hp_buckets` entry."""
    if state is None:
        return {}
    counts: dict[str, int] = {}
    for boss in state.live_bosses:
        if boss.hp is None:
            continue
        key = boss.name or PRIMARY_BOSS_KEY
        counts[key] = counts.get(key, 0) + 1
    primary = state.primary_boss() if not counts else None
    if primary is not None and primary.hp is not None:
        counts[PRIMARY_BOSS_KEY] = 1
    return counts


def live_boss_names(state: CanonicalState | None) -> tuple[str, ...]:
    """A multiset of live boss names, used to detect boss-set changes between frames."""
    if state is None:
        return ()
    return tuple(sorted(boss.name or PRIMARY_BOSS_KEY for boss in state.live_bosses))


def closest_boss_distance(state: CanonicalState | None) -> float | None:
    """Distance from the player centre to the nearest boss centre, or None.

    Only frames that report both a usable player box and at least one usable boss box
    produce a value; anything else yields None, which the caller treats as "no
    measurement" rather than as zero.
    """
    if state is None or state.player is None or not state.player.has_box:
        return None
    px, py = state.player.center
    best: float | None = None
    for boss in state.live_bosses:
        bx, by = boss.center
        distance = ((bx - px) ** 2 + (by - py) ** 2) ** 0.5
        best = distance if best is None else min(best, distance)
    if best is None:
        # ``primary_boss()`` already rejects the producer's no-boss sentinel, so a
        # frame with an empty ``bosses[]`` never measures a distance to (0, 0).
        primary = state.primary_boss()
        if primary is not None and primary.has_box:
            bx, by = primary.center
            best = ((bx - px) ** 2 + (by - py) ** 2) ** 0.5
    return best


def band_potential(distance: float | None, preferred: float, tolerance: float) -> float | None:
    """Potential for the preferred-distance band: flat (0) inside, negative outside.

    ``Phi(d) = -max(0, |d - preferred| - tolerance)``.  Flat inside the band means merely
    being at the preferred distance earns nothing; only moving *toward* the band from
    outside is rewarded.  Returning ``None`` for a missing measurement keeps the caller
    from inventing a distance.
    """
    if distance is None:
        return None
    return -max(0.0, abs(distance - preferred) - tolerance)


# ------------------------------------------------------------------- the calculator


class RewardCalculator:
    """Computes one step's reward from the previous and current canonical states.

    Exposed also as :data:`RewardManager`.  It is a pure function of state plus a little
    whiff bookkeeping, so swapping the RL algorithm later never touches it.
    """

    def __init__(
        self,
        config: RewardConfig | None = None,
        action_config: ActionConfig | None = None,
    ) -> None:
        self.config = config or RewardConfig()
        self.action_config = action_config or ActionConfig()
        self._prev_hp: dict[str, int] = {}
        self._prev_hp_counts: dict[str, int] = {}
        self._prev_live_names: tuple[str, ...] = ()
        self._prev_distance: float | None = None
        self._prev_player: PlayerState | None = None
        self._prev_action_buttons: tuple[str, ...] | None = None
        #: Pending attack/spell events awaiting a hit; each is ``(kind, deadline_step)``.
        self._pending_whiffs: list[tuple[str, int]] = []
        self._step_index = 0
        #: Per-episode tracking for multi-phase boss defeats (e.g. phase-1 mantis_lord
        #: disappearing through a blank cutscene before phase-2 sisters appear).
        self._damaged_bosses: set[str] = set()
        self._paid_defeats: set[str] = set()
        self._active_phase_bosses: set[str] = set()

    def reset(self) -> None:
        self._prev_hp = {}
        self._prev_hp_counts = {}
        self._prev_live_names = ()
        self._prev_distance = None
        self._prev_player = None
        self._prev_action_buttons = None
        self._pending_whiffs = []
        self._step_index = 0
        self._damaged_bosses = set()
        self._paid_defeats = set()
        self._active_phase_bosses = set()

    def prime(self, state: CanonicalState | None) -> None:
        """Seed the baselines from an observation without emitting reward.

        Used by ``reset()`` so the first ``step()`` measures a real change rather than a
        jump from "nothing" to the first frame.
        """
        self._prev_hp = boss_hp_buckets(state)
        self._prev_hp_counts = boss_hp_bucket_counts(state)
        self._prev_live_names = live_boss_names(state)
        self._prev_distance = closest_boss_distance(state)
        self._prev_player = state.player if state is not None else None
        self._active_phase_bosses = set(self._prev_hp)

    def compute(
        self,
        current: CanonicalState,
        *,
        previous: CanonicalState | None = None,
        action_buttons: Sequence[str] | None = None,
        fresh_observation: bool = True,
        action_failed: bool = False,
    ) -> RewardBreakdown:
        """Compute the reward for a transition into ``current``.

        ``previous`` defaults to the internal baseline, which is what makes the first
        step of an episode a well-defined "no change yet" rather than a spurious delta.

        ``current`` may be ``None``: that is a step for which no frame has ever arrived (the
        environment returns an explicit all-padding observation rather than a fabricated
        state).  There is no state to score, so the breakdown is the documented
        ``first_step`` one -- no term, total zero -- rather than a crash or an invented delta.
        The episode verdict is what decides whether such a step continues or truncates.
        """
        cfg = self.config
        breakdown = RewardBreakdown()
        raw: dict[str, float] = {}
        if current is None:
            breakdown.first_step = True
            raw["damage_dealt"] = 0.0
            breakdown.raw = raw
            return breakdown

        prev_hp = self._prev_hp if previous is None else boss_hp_buckets(previous)
        cur_hp = boss_hp_buckets(current)
        prev_hp_counts = (
            self._prev_hp_counts if previous is None else boss_hp_bucket_counts(previous)
        )
        cur_hp_counts = boss_hp_bucket_counts(current)
        prev_live_names = (
            self._prev_live_names if previous is None else live_boss_names(previous)
        )
        cur_live_names = live_boss_names(current)
        prev_distance = self._prev_distance if previous is None else closest_boss_distance(previous)
        cur_distance = closest_boss_distance(current)
        prev_player = (previous.player if previous is not None else self._prev_player)
        cur_player = current.player

        # ------------------------------------------------------------ damage dealt
        damage = 0.0
        for key, hp in cur_hp.items():
            if key not in prev_hp:
                continue
            # A member appearing or leaving changes the summed HP without any damage
            # being dealt; only compare frames whose group membership is identical.
            if prev_hp_counts.get(key, 0) != cur_hp_counts.get(key, 0):
                continue
            delta = prev_hp[key] - hp
            if delta > 0:
                breakdown.hp_deltas[key] = delta
                damage += delta
                self._damaged_bosses.add(key)
        raw["damage_dealt"] = damage
        if damage and cfg.damage_dealt_normalizer:
            breakdown.damage_dealt = cfg.damage_dealt_weight * damage / cfg.damage_dealt_normalizer

        # ------------------------------------------------------------ damage taken
        # Player HP is present in the schema; a genuine loss is a strictly positive drop
        # between two frames that both reported it.  Missing HP on either frame means "no
        # measurement", never a fabricated hit.
        hp_lost = 0
        if (
            prev_player is not None and cur_player is not None
            and prev_player.hp is not None and cur_player.hp is not None
            and cur_player.hp < prev_player.hp
        ):
            hp_lost = prev_player.hp - cur_player.hp
        breakdown.player_hp_lost = hp_lost
        raw["damage_taken"] = float(hp_lost)
        if hp_lost and cfg.damage_taken_normalizer:
            breakdown.damage_taken = (
                -abs(cfg.damage_taken_penalty) * hp_lost / cfg.damage_taken_normalizer
            )

        # ----------------------------------------------------------- boss defeat
        # A bucket whose last reported HP reached zero and which then left the array is
        # defeated.  A boss that merely disappears (the mod also drops bosses on a scene
        # change) is not, unless the removal rule below is enabled.
        defeated_names: set[str] = set()
        defeated_count = 0
        for key, hp in prev_hp.items():
            if key not in cur_hp and hp <= 0:
                defeated_names.add(key)
                defeated_count += 1

        # The Godhome Mantis Lords' clones are destroyed before HP reaches zero, so the
        # rule above can never fire for them.  When opted in, a group that lost a member
        # between two non-empty frames is counted as a defeat.  A total wipe (death,
        # scene change, or the final kill) is deliberately not paid here: the explicit
        # ``boss_defeated`` signal pays the win, and a scene change must never pay one.
        if cfg.boss_defeat_on_removal and cur_live_names:
            for key, before in prev_hp_counts.items():
                after = cur_hp_counts.get(key, 0)
                removed = before - after
                if removed > 0 and key not in defeated_names:
                    defeated_names.add(key)
                    defeated_count += removed

        # Multi-phase transition fallback: a single-boss phase (such as phase 1 of Sisters
        # of Battle, ``mantis_lord``) leaves ``bosses[]`` empty during the inter-phase
        # cutscene before the next phase spawns new boss names (``mantis_lord_s1/s2/s3``).
        # The non-empty guard above cannot fire across that empty gap, and a coarse decision
        # rate can skip the ``hp <= 0`` frame.  Once genuinely new boss names appear, any
        # vanished, previously-damaged boss from the prior phase that has not already been
        # paid is credited once.  Deaths and scene resets clear the tracker without spawning
        # a new phase, so a total wipe can never misfire.
        if cfg.boss_defeat_on_removal and cur_hp:
            cur_names = set(cur_hp)
            if self._active_phase_bosses and (cur_names - self._active_phase_bosses):
                for prev_name in sorted(self._active_phase_bosses - cur_names):
                    if (
                        prev_name in self._damaged_bosses
                        and prev_name not in defeated_names
                        and prev_name not in self._paid_defeats
                    ):
                        defeated_names.add(prev_name)
                        defeated_count += 1
            self._active_phase_bosses = cur_names
        elif cur_hp:
            self._active_phase_bosses = set(cur_hp)

        if defeated_names:
            self._paid_defeats.update(defeated_names)
        defeated = tuple(sorted(defeated_names))
        breakdown.defeated_bosses = defeated
        raw["boss_defeat"] = float(defeated_count)
        if defeated_count:
            breakdown.boss_defeat = cfg.boss_defeat_weight * defeated_count
        # A kill's final blow is usually the frame the removed boss disappears on, which
        # is not a measured HP delta; do not charge it as a whiff.
        hit_landed = damage > 0.0 or defeated_count > 0

        # ------------------------------------------------------ distance shaping
        # A boss leaving or joining changes the nearest-boss distance without the player
        # moving; shaping across that frame would credit or charge a phantom approach.
        same_boss_set = prev_live_names == cur_live_names
        if (
            same_boss_set
            and prev_distance is not None
            and cur_distance is not None
            and cfg.distance_shaping_normalizer
        ):
            raw["distance_shaping"] = prev_distance - cur_distance
            breakdown.distance_shaping = (
                cfg.distance_shaping_weight
                * (prev_distance - cur_distance)
                / cfg.distance_shaping_normalizer
            )

        # ---------------------------------------------------------- distance band
        if cfg.distance_band_weight and same_boss_set:
            prev_potential = band_potential(
                prev_distance, cfg.preferred_distance, cfg.distance_band_tolerance
            )
            cur_potential = band_potential(
                cur_distance, cfg.preferred_distance, cfg.distance_band_tolerance
            )
            if prev_potential is not None and cur_potential is not None:
                raw["distance_band"] = cur_potential - prev_potential
                breakdown.distance_band = (
                    cfg.distance_band_weight * (cur_potential - prev_potential)
                )

        # ------------------------------------------------------- whiff resolution
        # An attack run or a soul-spending spell observed on a fresh frame starts a
        # pending whiff; a later boss-damage event within the window satisfies it.  Only
        # fresh frames advance the window, so a stale re-read cannot age a pending whiff.
        whiffs = {"attack": 0, "spell": 0}
        if fresh_observation:
            self._step_index += 1
            if hit_landed:
                self._pending_whiffs.clear()
            else:
                still_pending: list[tuple[str, int]] = []
                for kind, deadline in self._pending_whiffs:
                    if self._step_index > deadline:
                        whiffs[kind] += 1
                    else:
                        still_pending.append((kind, deadline))
                self._pending_whiffs = still_pending

            # New events this step (only if no hit landed in the same step already).
            if not hit_landed:
                prev_attacking = bool(prev_player.attacking) if prev_player is not None else False
                cur_attacking = bool(cur_player.attacking) if cur_player is not None else False
                if cur_attacking and not prev_attacking:
                    self._pending_whiffs.append(("attack", self._step_index + cfg.whiff_window_steps))
                spell_cast = (
                    prev_player is not None and cur_player is not None
                    and prev_player.mp is not None and cur_player.mp is not None
                    and cur_player.mp < prev_player.mp
                )
                if spell_cast:
                    self._pending_whiffs.append(("spell", self._step_index + cfg.whiff_window_steps))

        raw["whiffed_attack"] = float(whiffs["attack"])
        raw["whiffed_spell"] = float(whiffs["spell"])
        if whiffs["attack"]:
            breakdown.whiffed_attack = -abs(cfg.whiffed_attack_penalty) * whiffs["attack"]
        if whiffs["spell"]:
            breakdown.whiffed_spell = -abs(cfg.whiffed_spell_penalty) * whiffs["spell"]
        breakdown.whiffs = {k: v for k, v in whiffs.items() if v}

        # ------------------------------------------------------------ flat terms
        raw["step_penalty"] = 1.0
        breakdown.step_penalty = -abs(cfg.step_penalty)
        # The noop bonus pays for an action that holds nothing.  The explicit ``noop`` slot
        # and an all-zeros vector are the same held state (an empty one), so both are paid
        # the same -- there is no action with buttons that also means "do nothing".
        if action_buttons is not None:
            raw["noop_reward"] = 0.0 if action_buttons else 1.0
            if not action_buttons:
                breakdown.noop_reward = abs(cfg.noop_reward_weight)
        if not fresh_observation:
            raw["state_timeout_penalty"] = 1.0
            breakdown.state_timeout_penalty = -abs(cfg.state_timeout_penalty)
        if action_failed:
            raw["action_failure_penalty"] = 1.0
            breakdown.action_failure_penalty = -abs(cfg.action_failure_penalty)

        # -------------------------------------------------------- action penalty
        if cfg_penalty := self.action_config.attack_action_penalty:
            if action_buttons is not None and tuple(action_buttons) != self._prev_action_buttons:
                if is_attack_like(action_buttons):
                    raw["action_penalty"] = 1.0
                    breakdown.action_penalty = -abs(cfg_penalty)

        if previous is None and not self._prev_hp and not self._prev_distance:
            breakdown.first_step = True

        breakdown.raw = raw

        # Update baselines.
        self._prev_hp = cur_hp
        self._prev_hp_counts = cur_hp_counts
        self._prev_live_names = cur_live_names
        self._prev_distance = cur_distance
        self._prev_player = cur_player
        if action_buttons is not None:
            self._prev_action_buttons = tuple(action_buttons)

        return breakdown


#: The reward manager is the calculator; the alias names the role it plays in the RL loop.
RewardManager = RewardCalculator
