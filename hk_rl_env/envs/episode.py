"""Episode lifecycle: termination and truncation.

Gymnasium separates the two and so does this module:

* ``terminated`` -- a genuine terminal event of the environment: the boss was defeated,
  the player died, or an explicit external signal fired.
* ``truncated`` -- an external limit stopped the episode: the step budget, the wall-clock
  budget, a state-source timeout, or the end of a replay file.

Available terminal signals
--------------------------
The verified producer schema carries **no** death or victory flag.  What exists is:

* ``bosses[].hp`` -- a boss whose last reported HP reached zero and which then left the
  array.  That is a *derived* defeat signal and is therefore **opt-in**
  (``episode.terminate_on_boss_defeat``), because the mod also drops bosses on a scene
  change and a disappearance alone is not proof of anything.
* Explicit optional fields (``player_dead``, ``boss_defeated``, ``external_signal``,
  ``scene``, ``paused``, ``episode_reset``) -- read only when a record actually contains
  them (see :data:`hk_rl_env.state.validate.OPTIONAL_SIGNAL_FIELDS`).  The producer emits
  the latched ``player_dead`` / ``boss_defeated`` outcome fields; the rest are the
  documented extension point, and mock mode uses them.
* The player's HP falling between two steps -- an opt-in terminal signal
  (``episode.terminate_on_player_damage``) that ends the attempt on the first lost mask.

Nothing here infers a terminal event from an arbitrary missing field.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping

from ..config import EpisodeConfig, OnStateTimeout
from ..state.schema import CanonicalState

__all__ = [
    "EpisodeSignals",
    "EpisodeTracker",
    "TERMINATION_REASONS",
    "TRUNCATION_REASONS",
]

LOG = logging.getLogger("hk_rl_env.envs.episode")

#: Documented reason codes carried in ``info['episode']['reason']``.
TERMINATION_REASONS = (
    "boss_defeated",
    "player_dead",
    "player_damaged",
    "external_signal",
)
TRUNCATION_REASONS = (
    "step_limit",
    "time_limit",
    "state_timeout",
    "replay_exhausted",
    "closed",
    "worker_stopped",
)


@dataclass(frozen=True)
class EpisodeSignals:
    """The episode verdict for one step."""

    terminated: bool = False
    truncated: bool = False
    reason: str = ""
    boss_defeated: bool = False
    player_dead: bool = False
    player_damaged: bool = False
    external: bool = False
    #: Cumulative player hits (HP falls) in this episode, including the step reported here.
    #: ``0`` is a hitless attempt; an attempt that ends on the first lost mask reports 1.
    player_hits: int = 0

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    def as_dict(self) -> dict[str, Any]:
        return {
            "terminated": self.terminated,
            "truncated": self.truncated,
            "reason": self.reason,
            "boss_defeated": self.boss_defeated,
            "player_dead": self.player_dead,
            "player_damaged": self.player_damaged,
            "external": self.external,
            "player_hits": self.player_hits,
        }


def _player_took_damage(
    previous: CanonicalState | None, current: CanonicalState | None
) -> bool:
    """True when the player's HP fell between the two states.

    Only a *fall* counts: healing (HP up) and unavailable HP (``None``) are not damage.
    The comparison is between step observations, so damage that happened on a skipped
    frame still shows up here.
    """
    if previous is None or current is None:
        return False
    before = previous.player.hp if previous.player is not None else None
    after = current.player.hp if current.player is not None else None
    if before is None or after is None:
        return False
    return after < before


def _boss_zero_hp(state: CanonicalState | None) -> bool:
    """True when every boss present in ``state`` is already at zero HP.

    Used only as *supporting* evidence for an opt-in defeat termination; the caller
    still requires the boss to have left the array.
    """
    if state is None or not state.live_bosses:
        return False
    return all(boss.hp is not None and boss.hp <= 0 for boss in state.live_bosses)


def _player_clearly_alive(state: CanonicalState | None) -> bool:
    """True when the frame reports a living player (HP known and above zero)."""
    return (
        state is not None
        and state.player is not None
        and state.player.hp is not None
        and state.player.hp > 0
    )


def _fight_clearly_alive(state: CanonicalState | None) -> bool:
    """True when a live boss with unknown-or-positive HP is present in the frame."""
    if state is None:
        return False
    return any(boss.hp is None or boss.hp > 0 for boss in state.live_bosses)



class EpisodeTracker:
    """Decides when an episode ends and why."""

    def __init__(self, config: EpisodeConfig | None = None) -> None:
        self.config = config or EpisodeConfig()
        self._zero_hp_seen = False
        self._player_hits = 0

    def reset(self) -> None:
        self._zero_hp_seen = False
        self._player_hits = 0

    def update(
        self,
        *,
        step_count: int,
        elapsed_s: float,
        current: CanonicalState | None,
        previous: CanonicalState | None = None,
        signals: Mapping[str, Any] | None = None,
        fresh_observation: bool = True,
        replay_exhausted: bool = False,
        closed: bool = False,
    ) -> EpisodeSignals:
        """Return this step's episode verdict.

        Checks run in a fixed order so the reason reported is the most specific one:
        explicit terminal signals first, then explicit external signals, then the
        opt-in player-damage rule, then the opt-in derived defeat, then the truncation
        limits.  ``player_dead`` therefore wins over ``player_damaged`` on the same step.
        """
        cfg = self.config
        signals = dict(signals or {})

        raw_player_dead = bool(signals.get("player_dead"))
        raw_boss_defeated = bool(signals.get("boss_defeated"))
        external = bool(signals.get("external_signal")) or bool(signals.get("episode_reset"))

        # The producer latches its outcome fields, and the flag can also flicker while a
        # reset settles: the Sisters of Battle capture showed `player_dead: true` on frames
        # with 9 player masks.  An edge is not enough (the field is absent on some frames,
        # which re-arms a later true).  Trust the state instead: a living player is not a
        # death, and a live boss with positive-or-unknown HP is not a victory.  A missing
        # HP/state is not a contradiction -- the explicit flag is then the only evidence.
        player_dead = raw_player_dead and not _player_clearly_alive(current)
        boss_defeated = raw_boss_defeated and not _fight_clearly_alive(current)

        # Count the hit before the verdict: the step that ends an attempt on the first lost
        # mask reports ``player_hits == 1``, a hitless step never increments, and healing or
        # missing HP is not a hit.  The count is reported even when damage is not terminal.
        player_damaged = _player_took_damage(previous, current)
        if player_damaged:
            self._player_hits += 1

        def verdict(**kwargs: Any) -> EpisodeSignals:
            return EpisodeSignals(player_hits=self._player_hits, **kwargs)

        # Track whether a zero-HP boss has been observed, so the opt-in defeat rule can
        # require positive evidence rather than a bare disappearance.
        if _boss_zero_hp(current):
            self._zero_hp_seen = True

        if player_dead and cfg.terminate_on_external_signal:
            return verdict(terminated=True, reason="player_dead", player_dead=True)

        if boss_defeated and cfg.terminate_on_external_signal:
            return verdict(terminated=True, reason="boss_defeated", boss_defeated=True)

        if external and cfg.terminate_on_external_signal:
            return verdict(terminated=True, reason="external_signal", external=True)

        if cfg.terminate_on_player_damage and player_damaged:
            return verdict(
                terminated=True, reason="player_damaged", player_damaged=True
            )

        if (
            cfg.terminate_on_boss_defeat
            and self._zero_hp_seen
            and previous is not None
            and previous.live_bosses
            and current is not None
            and not current.live_bosses
        ):
            return verdict(terminated=True, reason="boss_defeated", boss_defeated=True)

        if closed:
            return verdict(truncated=True, reason="closed")

        if step_count >= cfg.max_episode_steps:
            return verdict(truncated=True, reason="step_limit")

        if cfg.max_episode_seconds > 0 and elapsed_s >= cfg.max_episode_seconds:
            return verdict(truncated=True, reason="time_limit")

        if replay_exhausted:
            return verdict(truncated=True, reason="replay_exhausted")

        if not fresh_observation and cfg.on_state_timeout is OnStateTimeout.TRUNCATE:
            return verdict(truncated=True, reason="state_timeout")

        return verdict()
