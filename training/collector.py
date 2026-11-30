"""Rollout collection across several environments, with the global transition budget.

The rule this module implements, and the reason it exists rather than just calling
:func:`hk_rl_env.rl.sampler.collect_parallel`:

    One rollout is **a global number of valid transitions**, not an episode and not a fixed
    number of steps per environment.

All healthy training instances contribute to one shared
:class:`~training.rollout.RolloutBuffer`.  Instances are free to contribute different
amounts.  Once the global target is reached dispatch stops, in-flight actions finish, and
**overshoot is kept** -- a valid completed transition is never thrown away for being over
budget.  A long fight never holds an update up, because nothing waits for an episode to end.

Which steps count
-----------------
Only a completed, valid transition is accepted.  An action request, an acknowledgement, a
repeated state update, a rejected command and an unfinished action are all *not* transitions
on their own, and the environment's ``info`` is what tells them apart, so
:class:`~hk_rl_env.rl.sampler.TransitionCollector` is used for the episode/step stamping and
its genuine-terminal auto-reset while the classification happens here.  A step whose
observation was not fresh did not advance the state and is dropped; the same
``(env_id, episode_id, step_id)`` can never be accepted twice, so a retried or repeated
message cannot become a second row.

The sampling boundary is not a terminal
---------------------------------------
When the budget is reached, each instance left mid-episode is **forcibly reset** rather than
preserved across updates.  Its unfinished transition keeps no bootstrap (see
:meth:`~training.rollout.RolloutBuffer.rows_needing_bootstrap` and
:func:`~training.rollout.compute_gae`, which give it ``continuation = 0``), its final
observation is discarded, and the environment is re-armed before the next rollout
-- in the instance's own collection thread, so the instances restart concurrently instead
of one after another (a live reset is a scene load, and serialising them cost several
seconds per rollout on every training game, the visible one included).  A genuine
terminal that happened *before* the boundary keeps its true termination semantics, and the
collector never resets an instance the environment has already re-armed -- so a real fight
restart is never sent twice.

Recurrent state
---------------
When the policy has a GRU, each worker owns the hidden state its next action continues from.
The policy itself is stateless, so instances on separate threads never share it. The worker
clears it at ``begin_rollout``, at the forced boundary reset, and whenever the collector's
``current_episode_id`` changes (a genuine terminal's auto-reset). A dropped or stale step
still advances it, because the policy did run on that observation; only accepted rows store
it in the rollout.

Instance health
---------------
Every instance is driven independently and its failures are contained: an exception, an
observation the model refuses, or exceeding the collection deadline marks **that** instance
unhealthy and stops it while the others carry on.  If no healthy instance remains the rollout
raises, naming each instance's failure, instead of spinning forever.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from hk_rl_env.envs.hk_env import HollowKnightEnv
from hk_rl_env.config import Mode
from hk_rl_env.rl.metrics import flatten_mapping
from hk_rl_env.rl.sampler import TransitionCollector
from hk_rl_env.rl.transition import Transition

from .batching import (
    BatchedPolicyServer,
    BatcherClosed,
    BatcherTimeout,
    BatchingStats,
)
from .config import SamplingConfig
from .policy import BernoulliPolicy, PolicyStep
from .rollout import RolloutBuffer

LOG = logging.getLogger("training.collector")

__all__ = [
    "RolloutCollectionError",
    "InstanceMeasures",
    "EpisodeRecord",
    "UnfinishedEpisode",
    "RolloutMeasures",
    "RolloutCollector",
]


class RolloutCollectionError(RuntimeError):
    """Raised when a rollout cannot be collected at all (no healthy instance, no rows)."""


@dataclass
class InstanceMeasures:
    """One instance's contribution to one rollout, and what it refused."""

    instance_id: str
    accepted: int = 0
    completed: int = 0
    duplicates: int = 0
    stale: int = 0
    rejected: int = 0
    cancelled: int = 0
    timed_out: int = 0
    failed: int = 0
    discarded: int = 0
    attempts: int = 0
    episodes_finished: int = 0
    forced_resets: int = 0
    healthy: bool = True
    error: str | None = None
    stopped_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "accepted": self.accepted,
            "completed": self.completed,
            "duplicates": self.duplicates,
            "stale": self.stale,
            "rejected": self.rejected,
            "cancelled": self.cancelled,
            "timed_out": self.timed_out,
            "failed": self.failed,
            "discarded": self.discarded,
            "attempts": self.attempts,
            "episodes_finished": self.episodes_finished,
            "forced_resets": self.forced_resets,
            "healthy": self.healthy,
            "error": self.error,
            "stopped_reason": self.stopped_reason,
        }


@dataclass
class EpisodeRecord:
    """One episode that actually finished inside a rollout."""

    instance_id: str
    episode_id: int
    decisions: int
    frames: int
    total_reward: float
    terminated: bool
    truncated: bool
    reason: str
    boss_defeated: bool
    player_dead: bool
    #: Boss HP removed during the fight, in HP points: the sum of the environment's own
    #: ``raw['damage_dealt']`` over the episode's steps.  The same quantity
    #: ``eval/boss_hp_decrease`` uses, so training and evaluation report one definition.
    boss_hp_decrease: float = 0.0
    #: Cumulative player hits (HP falls) in the episode.  ``0`` is a hitless attempt.
    player_hits: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "episode_id": self.episode_id,
            "decisions": self.decisions,
            "frames": self.frames,
            "total_reward": self.total_reward,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "reason": self.reason,
            "boss_defeated": self.boss_defeated,
            "player_dead": self.player_dead,
            "boss_hp_decrease": self.boss_hp_decrease,
            "player_hits": self.player_hits,
        }


@dataclass
class UnfinishedEpisode:
    """An episode still in progress at the sampling boundary -- cut or carried over."""

    instance_id: str
    episode_id: int
    decisions: int
    frames: int
    total_reward: float
    boss_defeated: bool
    player_dead: bool
    boss_hp_decrease: float = 0.0
    forced_reset: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "episode_id": self.episode_id,
            "decisions": self.decisions,
            "frames": self.frames,
            "total_reward": self.total_reward,
            "boss_defeated": self.boss_defeated,
            "player_dead": self.player_dead,
            "boss_hp_decrease": self.boss_hp_decrease,
            "forced_reset": bool(self.forced_reset),
        }


@dataclass
class RolloutMeasures:
    """Everything one rollout produced, in the shape the metrics logger wants."""

    rollout_index: int
    policy_version: int
    target_transitions: int
    accepted_transitions: int
    samples: int
    attempts: int
    duration_s: float
    stopped_reason: str
    forced_resets: int
    instances: dict[str, InstanceMeasures] = field(default_factory=dict)
    episodes: list[EpisodeRecord] = field(default_factory=list)
    unfinished: list[UnfinishedEpisode] = field(default_factory=list)
    healthy_instances: int = 0
    #: Mean per-step reward components, taken from ``info['reward']`` as the environment
    #: reports them (weighted terms, raw inputs and diagnostics).  Nothing is invented here.
    reward_terms: dict[str, float] = field(default_factory=dict)
    #: Batching counters for this rollout, or ``None`` when batching was not used.
    batching: BatchingStats | None = None

    @property
    def transitions_per_second(self) -> float:
        return self.accepted_transitions / self.duration_s if self.duration_s > 0 else 0.0

    @property
    def overshoot(self) -> int:
        return max(0, self.accepted_transitions - self.target_transitions)

    def totals(self, name: str) -> int:
        return int(sum(getattr(m, name) for m in self.instances.values()))

    def as_metrics(self, *, prefix: str = "sampling/") -> dict[str, float]:
        """A flat record of the sampling phase (per-instance counters are summed)."""
        metrics: dict[str, float] = {
            f"{prefix}rollout_index": float(self.rollout_index),
            f"{prefix}policy_version": float(self.policy_version),
            f"{prefix}target_transitions": float(self.target_transitions),
            f"{prefix}accepted_transitions": float(self.accepted_transitions),
            f"{prefix}overshoot": float(self.overshoot),
            f"{prefix}samples": float(self.samples),
            f"{prefix}attempts": float(self.attempts),
            f"{prefix}duration_s": float(self.duration_s),
            f"{prefix}transitions_per_second": float(self.transitions_per_second),
            f"{prefix}instances_used": float(len(self.instances)),
            f"{prefix}instances_healthy": float(self.healthy_instances),
        }
        for name in (
            "completed", "duplicates", "stale", "rejected", "cancelled",
            "timed_out", "failed", "discarded", "forced_resets", "episodes_finished",
        ):
            metrics[f"{prefix}{name}"] = float(self.totals(name))
        for instance_id, measures in self.instances.items():
            metrics[f"{prefix}instance/{instance_id}/accepted"] = float(measures.accepted)
            metrics[f"{prefix}instance/{instance_id}/healthy"] = float(measures.healthy)
        stats = self.batching if self.batching is not None else BatchingStats(enabled=False)
        metrics.update(stats.as_metrics(prefix=f"{prefix}inference/"))
        return metrics

    def reward_metrics(self, *, prefix: str = "reward/") -> dict[str, float]:
        """Mean per-accepted-step reward components, flattened and prefixed."""
        return {f"{prefix}{key}": float(value) for key, value in self.reward_terms.items()}

    def episode_metrics(self, *, prefix: str = "episode/") -> dict[str, float]:
        """Episode-level aggregates for finished episodes, plus the ones the boundary cut."""
        metrics: dict[str, float] = {
            f"{prefix}finished": float(len(self.episodes)),
            f"{prefix}unfinished": float(len(self.unfinished)),
            f"{prefix}forced_resets": float(self.forced_resets),
            f"{prefix}boss_defeated": float(sum(e.boss_defeated for e in self.episodes)),
            f"{prefix}player_dead": float(sum(e.player_dead for e in self.episodes)),
        }
        if self.episodes:
            n = float(len(self.episodes))
            wins = float(sum(e.boss_defeated for e in self.episodes))
            hp_removed = sum(e.boss_hp_decrease for e in self.episodes)
            metrics[f"{prefix}mean_return"] = sum(e.total_reward for e in self.episodes) / n
            metrics[f"{prefix}mean_decisions"] = sum(e.decisions for e in self.episodes) / n
            metrics[f"{prefix}mean_frames"] = sum(e.frames for e in self.episodes) / n
            # The two quantities a fight is judged by: did it end in a kill, and how much
            # boss HP came off.  Both are per finished attempt; a truncated attempt counts
            # as a non-win because the fight did not end in the boss's defeat.
            metrics[f"{prefix}win_rate"] = wins / n
            metrics[f"{prefix}boss_hp_decrease"] = float(hp_removed)
            metrics[f"{prefix}mean_boss_hp_decrease"] = float(hp_removed) / n
            # Hitless progress: a finished attempt with no lost mask.  ``hitless_rate``
            # includes kills and failed attempts; ``hitless_boss_defeated`` counts only the
            # attempts that reached zero boss HP without taking a hit.
            hits = sum(e.player_hits for e in self.episodes)
            hitless = sum(1 for e in self.episodes if e.player_hits == 0)
            hitless_kills = sum(
                1 for e in self.episodes if e.player_hits == 0 and e.boss_defeated
            )
            decisions = sum(e.decisions for e in self.episodes)
            metrics[f"{prefix}mean_player_hits"] = hits / n
            metrics[f"{prefix}hitless_rate"] = hitless / n
            metrics[f"{prefix}hitless_boss_defeated"] = float(hitless_kills)
            if decisions:
                metrics[f"{prefix}damage_per_decision"] = float(hp_removed) / decisions
        if self.unfinished:
            n = float(len(self.unfinished))
            metrics[f"{prefix}unfinished_mean_decisions"] = (
                sum(u.decisions for u in self.unfinished) / n
            )
            metrics[f"{prefix}unfinished_mean_return"] = (
                sum(u.total_reward for u in self.unfinished) / n
            )
        for reason in ("boss_defeated", "player_dead", "player_damaged", "external_signal"):
            metrics[f"{prefix}terminated/{reason}"] = float(
                sum(1 for e in self.episodes if e.terminated and e.reason == reason)
            )
        for reason in (
            "step_limit", "time_limit", "state_timeout", "replay_exhausted", "closed"
        ):
            metrics[f"{prefix}truncated/{reason}"] = float(
                sum(1 for e in self.episodes if e.truncated and e.reason == reason)
            )
        return metrics

    def as_dict(self) -> dict[str, Any]:
        return {
            "rollout_index": self.rollout_index,
            "policy_version": self.policy_version,
            "target_transitions": self.target_transitions,
            "accepted_transitions": self.accepted_transitions,
            "overshoot": self.overshoot,
            "samples": self.samples,
            "attempts": self.attempts,
            "duration_s": self.duration_s,
            "stopped_reason": self.stopped_reason,
            "forced_resets": self.forced_resets,
            "instances": {k: v.as_dict() for k, v in self.instances.items()},
            "episodes": [e.as_dict() for e in self.episodes],
            "unfinished": [u.as_dict() for u in self.unfinished],
            "reward_terms": dict(self.reward_terms),
            "batching": (
                None if self.batching is None else self.batching.as_metrics(prefix="")
            ),
        }


def _raw_damage_dealt(reward: Any) -> float:
    """Boss HP removed by one step, from the environment's own reward breakdown.

    ``info['reward']`` is ``RewardBreakdown.as_dict()`` and ``raw['damage_dealt']`` is the
    sum of positive boss HP deltas in HP points -- the same quantity ``eval/boss_hp_decrease``
    accumulates.  A missing or non-numeric value means "no measurement", so it contributes
    nothing rather than inventing a hit.
    """
    if not isinstance(reward, Mapping):
        return 0.0
    raw = reward.get("raw")
    if not isinstance(raw, Mapping):
        return 0.0
    damage = raw.get("damage_dealt")
    if isinstance(damage, bool) or not isinstance(damage, (int, float)):
        return 0.0
    return float(damage)


@dataclass
class _TickPending:
    """One action the tick loop submitted and has not scored yet.

    The transition is only complete when the *next* decision frame arrives, so everything
    the step needs -- the observation the action was chosen from, the :class:`PolicyStep`
    that carries its log-probability/value/hidden states, and the command handle -- is kept
    here between ticks.  Level-based actions make this safe: the game holds the submitted
    buttons until the next command, so there is no gap to fill.
    """

    resolved: Any
    action_info: dict[str, Any]
    handle: Any
    step: PolicyStep
    observation: Any
    frame: Any


class _Worker:
    """One instance's collection state, private to :class:`RolloutCollector`."""

    __slots__ = (
        "instance_id", "env", "collector", "measures", "enabled", "error",
        "reset_needed", "cut_mid_episode", "pending_reset",
        "episode_id", "episode_decisions", "episode_return",
        "episode_start_frame", "episode_last_frame",
        "episode_boss_defeated", "episode_player_dead", "episode_boss_hp_decrease",
        "episode_player_hits",
        "hidden", "hidden_episode_id", "resetting", "pending",
    )

    def __init__(self, env: HollowKnightEnv) -> None:
        self.instance_id = env.instance_id
        self.env = env
        self.collector = TransitionCollector(env)
        self.measures = InstanceMeasures(instance_id=self.instance_id)
        self.enabled = True
        self.error: str | None = None
        #: The environment must be (re)armed before its next step.
        self.reset_needed = True
        #: The environment was left inside an unfinished episode, so the next
        #: ``begin_rollout`` resets it -- the forced episode termination.
        self.cut_mid_episode = False
        #: ``begin_rollout`` asked for the forced reset above; this instance's own
        #: collection thread performs it before its first step of the rollout.
        self.pending_reset = False
        self.episode_id = 0
        self.episode_decisions = 0
        self.episode_return = 0.0
        self.episode_start_frame: int | None = None
        self.episode_last_frame: int | None = None
        self.episode_boss_defeated = False
        self.episode_player_dead = False
        self.episode_boss_hp_decrease = 0.0
        self.episode_player_hits = 0
        #: The recurrent state the next action continues from, and the episode id it was
        #: produced under.  Owned by this worker only; the policy is stateless.
        self.hidden = None
        self.hidden_episode_id: int | None = None
        #: Tick mode: a reset is running on its own thread, so the loop must not touch
        #: this environment until it finishes.
        self.resetting = False
        #: Tick mode: the action submitted and not yet scored (see :class:`_TickPending`).
        self.pending: _TickPending | None = None

    def new_episode(self) -> None:
        """Clear the per-episode accumulators (the episode id comes from the next step)."""
        self.episode_decisions = 0
        self.episode_return = 0.0
        self.episode_start_frame = None
        self.episode_last_frame = None
        self.episode_boss_defeated = False
        self.episode_player_dead = False
        self.episode_boss_hp_decrease = 0.0
        self.episode_player_hits = 0

    @property
    def frame_span(self) -> int:
        start, last = self.episode_start_frame, self.episode_last_frame
        if start is None or last is None:
            return 0
        return max(0, last - start + 1)

    def snapshot(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "enabled": self.enabled,
            "error": self.error,
            "reset_needed": self.reset_needed,
            "pending_reset": self.pending_reset,
            "cut_mid_episode": self.cut_mid_episode,
            "episode_id": self.episode_id,
            "episode_decisions": self.episode_decisions,
            "has_hidden": self.hidden is not None,
        }


class RolloutCollector:
    """Drives every training environment until the global transition target is reached.

    Parameters
    ----------
    envs:
        The training environments.  Each is driven by its own
        :class:`~hk_rl_env.rl.sampler.TransitionCollector`, so instance isolation is the
        existing structural one and their state streams stay separate.
    policy:
        The policy every action in a rollout is drawn from.  One version per rollout: the
        collector records ``policy.policy_version`` when the rollout begins and *stops* if it
        changes mid-rollout, so transitions from two policies can never share an update.
    config:
        The :class:`~training.config.SamplingConfig`.
    buffer:
        The rollout to fill.  Reused across rollouts (cleared each time), so its target and
        version bookkeeping live in one place.
    """

    #: Grace a worker thread gets after the collection deadline to leave its current step
    #: before it is declared abandoned.  One step is bounded by the environment's
    #: ``episode.step_timeout_s`` (2 s in the live configs) plus the action-ack timeout, so
    #: this covers a mid-step worker without keeping a genuinely hung one alive for long.
    THREAD_ABANDON_GRACE_S = 5.0

    def __init__(
        self,
        envs: Sequence[HollowKnightEnv],
        policy: BernoulliPolicy,
        *,
        config: SamplingConfig | None = None,
        buffer: RolloutBuffer | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not envs:
            raise RolloutCollectionError("no training environments were given")
        self.config = config or SamplingConfig()
        self.config.validate()
        self.policy = policy
        self.clock = clock
        self.buffer = buffer if buffer is not None else RolloutBuffer()
        self._workers: list[_Worker] = [_Worker(env) for env in envs]
        ids = [w.instance_id for w in self._workers]
        if len(set(ids)) != len(ids):
            raise RolloutCollectionError(
                f"duplicate instance ids among the training environments: {sorted(ids)}"
            )
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._identities: set[tuple[str, int, int]] = set()
        self._accepted = 0
        self._attempts = 0
        self._policy_version = policy.policy_version
        self._deadline = 0.0
        self._stopped_reason = "not_started"
        self._rollout_index = 0
        self._episodes: list[EpisodeRecord] = []
        self._reward_totals: dict[str, float] = {}
        self._reward_steps = 0
        #: The batched inference server for the current ``collect()``, if enabled.
        self._batcher: BatchedPolicyServer | None = None
        #: The counters of the last rollout's batcher, read by ``_finalise``.
        self._last_batching: BatchingStats | None = None
        #: Tick mode: reset threads still running, joined (with a grace) before finalising.
        self._reset_threads: list[threading.Thread] = []
        #: Incremented by ``begin_rollout``; stale in-flight steps are ignored.
        self._generation = 0
        #: True when the configuration asks for batching and the policy supports it.
        self._batching_eligible = bool(self.config.batch_inference) and callable(
            getattr(policy, "act_batch", None)
        )

    # ------------------------------------------------------------------ properties
    @property
    def workers(self) -> tuple[Any, ...]:
        """The per-instance driver states, in configuration order.

        Each one exposes ``instance_id``, ``enabled``, ``error``, ``collector`` (its own
        :class:`~hk_rl_env.rl.sampler.TransitionCollector`), ``reset_needed``,
        ``cut_mid_episode`` and ``snapshot()``.  Read-only introspection: the collector is the
        only thing that drives them.
        """
        return tuple(self._workers)

    @property
    def instance_ids(self) -> tuple[str, ...]:
        return tuple(w.instance_id for w in self._workers)

    @property
    def healthy_instance_ids(self) -> tuple[str, ...]:
        return tuple(w.instance_id for w in self._workers if w.enabled)

    @property
    def instance_health(self) -> dict[str, bool]:
        return {w.instance_id: w.enabled for w in self._workers}

    @property
    def policy_version(self) -> int:
        return self._policy_version

    def diagnostics(self) -> list[dict[str, Any]]:
        """A per-instance snapshot, safe to call at any time."""
        return [w.snapshot() for w in self._workers]

    # ------------------------------------------------------------------ lifecycle
    def begin_rollout(self) -> None:
        """Re-arm the instances and start a fresh rollout under the current policy version.

        An instance left mid-episode by the previous sampling boundary is marked for reset --
        that reset *is* the forced episode termination -- while an instance the environment
        already re-armed after a genuine terminal is left alone, so a real fight restart is not
        sent twice.

        The reset itself is *not* performed here.  A live reset is a blocking scene load, and
        doing it in this loop made the instances restart one after another: the first one sat
        in its new fight with no action dispatched until the last one had loaded, which is
        several seconds per rollout in which the visible game does nothing.  Each instance
        performs its own reset in its collection thread instead (:meth:`_boundary_reset`), so
        they restart concurrently and step as soon as they are armed.
        """
        self._policy_version = self.policy.policy_version
        self.buffer.clear()
        self.buffer.policy_version = self._policy_version
        self.buffer.target_transitions = self.config.target_transitions
        self._identities.clear()
        self._accepted = 0
        self._attempts = 0
        self._stop.clear()
        self._generation += 1
        self._last_batching = None

        for worker in self._workers:
            worker.measures = InstanceMeasures(
                instance_id=worker.instance_id,
                healthy=worker.enabled,
                error=worker.error,
                stopped_reason=None if worker.enabled else "disabled",
            )
            if not worker.enabled:
                continue
            if (
                self.config.preserve_episodes_across_rollouts
                and worker.cut_mid_episode
                and not worker.resetting
            ):
                # Carry this unfinished fight into the next rollout instead of resetting:
                # drop any unscored tick-mode action from the previous policy version and
                # roll the recurrent state back to before that unscored step, while keeping
                # the episode accumulators and GRU hidden state intact.
                if worker.pending is not None:
                    worker.hidden = getattr(worker.pending.step, "hidden_in", worker.hidden)
                    worker.pending = None
                worker.reset_needed = False
                worker.pending_reset = False
                continue
            if worker.reset_needed and not worker.resetting:
                worker.pending_reset = True
                worker.reset_needed = False
            worker.cut_mid_episode = False
            # A new rollout never continues a recurrent state when the boundary resets:
            # every episode either ended or is cut by this boundary before collection begins.
            worker.hidden = None
            worker.hidden_episode_id = None
            # A tick-mode action left in flight at the sampling boundary belongs to the
            # rollout that just ended; its transition is not carried into this one.
            worker.pending = None
            worker.new_episode()

    def close(self) -> None:
        """Stop dispatching and close every environment.  Idempotent."""
        self._stop.set()
        if self._batcher is not None:
            try:
                self._batcher.close()
            except Exception:  # noqa: BLE001 - teardown must not raise
                pass
            self._batcher = None
        for worker in self._workers:
            try:
                worker.env.close()
            except Exception:  # noqa: BLE001 - close must not raise
                pass

    # ------------------------------------------------------------------ collection
    def collect(self, *, rollout_index: int = 0) -> RolloutMeasures:
        """Collect until the global target is reached, then finalise."""
        self._rollout_index = int(rollout_index)
        self._episodes = []
        self._reward_totals = {}
        self._reward_steps = 0
        self._stopped_reason = "target_reached"
        self._accepted = 0
        self._attempts = 0
        start = self.clock()
        self._deadline = start + self.config.collection_timeout_s
        self._stop.clear()

        try:
            if self.config.tick_mode:
                self._collect_tick()
            elif self._parallel_width() == 1:
                self._collect_sequential()
            else:
                if self._batching_eligible:
                    self._batcher = BatchedPolicyServer(
                        self.policy,
                        batch_size=self.config.inference_batch_size,
                        gather_ms=self.config.inference_gather_ms,
                        timeout_s=self.config.inference_timeout_s,
                    )
                self._collect_parallel()
        finally:
            # Whatever happened -- a target, a deadline, or an error raised out of a worker --
            # no further dispatch may happen for this rollout.  Closing the batcher here also
            # guarantees that no forward can overlap the PPO update that follows collection.
            self._stop.set()
            if self._batcher is not None:
                batcher = self._batcher
                self._batcher = None
                try:
                    self._last_batching = batcher.snapshot(reset=True)
                finally:
                    batcher.close()

        for worker in self._workers:
            if worker.enabled and worker.measures.attempts == 0 and not worker.measures.stopped_reason:
                worker.measures.stopped_reason = self._stopped_reason

        duration = max(0.0, self.clock() - start)
        measures = self._finalise(duration)
        self._raise_if_empty(measures)
        return measures

    def _raise_if_empty(self, measures: RolloutMeasures) -> None:
        if measures.accepted_transitions > 0:
            return
        if measures.healthy_instances == 0:
            detail = "; ".join(
                f"{m.instance_id}: {m.error or m.stopped_reason or 'stopped'}"
                for m in measures.instances.values()
            )
            raise RolloutCollectionError(
                f"no healthy training instance remains ({detail})"
            )
        raise RolloutCollectionError(
            f"the rollout accepted no valid transitions from {measures.healthy_instances} "
            f"healthy instance(s) in {measures.duration_s:.3f}s "
            f"({measures.totals('attempts')} attempts: stale={measures.totals('stale')}, "
            f"duplicates={measures.totals('duplicates')}, "
            f"discarded={measures.totals('discarded')})"
        )

    # ------------------------------------------------------------------ worker loop
    def _parallel_width(self) -> int:
        """1 means sequential; otherwise how many instances are driven at once."""
        healthy = sum(1 for w in self._workers if w.enabled)
        if self.config.max_workers is None:
            return max(1, healthy)
        return max(1, min(self.config.max_workers, healthy))

    def _collect_sequential(self) -> None:
        while not self._stop.is_set():
            progressed = False
            for worker in self._workers:
                if self._stop.is_set():
                    break
                if self._step_once(worker):
                    progressed = True
            if not progressed:
                if self._accepted < self.config.target_transitions:
                    # Every worker stopped for its own reason (its step cap, or disabled)
                    # before the budget was met.
                    self._stopped_reason = "instances_stopped"
                break

    def _collect_parallel(self) -> None:
        width = self._parallel_width()
        healthy = [w for w in self._workers if w.enabled]
        started: list[tuple[threading.Thread, _Worker]] = []
        try:
            for start in range(0, len(healthy), width):
                if self._stop.is_set() or self.clock() >= self._deadline:
                    break
                batch = [
                    (
                        threading.Thread(
                            target=self._run_worker,
                            args=(worker,),
                            name=f"hk-rollout-{worker.instance_id}",
                            daemon=True,
                        ),
                        worker,
                    )
                    for worker in healthy[start : start + width]
                ]
                started.extend(batch)
                for thread, _worker in batch:
                    thread.start()
                for thread, _worker in batch:
                    remaining = self._deadline - self.clock()
                    if remaining <= 0:
                        break
                    thread.join(remaining)
        finally:
            self._stop.set()
            if self.clock() >= self._deadline and any(
                thread.is_alive() for thread, _ in started
            ):
                self._stopped_reason = "collection_deadline"
                # Give a thread that is merely mid-step the time to come back out before
                # calling it abandoned.  ``_step_once`` re-checks the deadline and ``_stop``
                # between steps, so a worker exits as soon as its current step returns -- a
                # rollout that overshoots the deadline by a second must not cost every
                # instance (and, when every instance was mid-step, the whole run).
                grace_deadline = self.clock() + self.THREAD_ABANDON_GRACE_S
                for thread, _worker in started:
                    thread.join(max(0.0, grace_deadline - self.clock()))
                for thread, worker in started:
                    if thread.is_alive():
                        # A thread still inside its environment cannot be killed, so the
                        # instance is disabled rather than reused: starting a second thread
                        # on the same environment would be a data race, not a retry.
                        self._disable(
                            worker,
                            "thread_timeout",
                            f"the instance did not finish within "
                            f"{self.config.collection_timeout_s}s (+"
                            f"{self.THREAD_ABANDON_GRACE_S:g}s grace); its thread was "
                            "abandoned and the instance is disabled, because a thread may "
                            "still be inside it and it cannot be safely reused",
                        )
            for thread, _worker in started:
                thread.join(5.0)

    # ------------------------------------------------------------------ tick loop
    def _collect_tick(self) -> None:
        """Collect with one thread and one clock (``sampling.tick_mode``).

        Each tick reads every instance's newest frame without blocking, completes the
        previous action of every instance whose next decision frame is due, runs **one**
        forward for every instance ready to decide now, submits the actions and drains the
        acknowledgements once for the whole batch.  Inference therefore never sits inside
        an instance's decision cycle the way it does when each worker blocks on its own
        request: the game clock keeps running during the forward, and a 9-instance batch
        costs one forward rather than nine serialised round trips through a queue.

        What does **not** change: how reward and the episode verdict are computed (the
        environment's ``_complete_step``) and how steps are classified and stamped
        (``_account``/``_track_episode``).  Which frames are decisions is now the tick
        period itself -- ``1 / (decisions_per_second * game_speed)`` -- with a fresh frame
        required on every tick, so the game-time cadence is the configured one.  A reset
        still blocks a scene load, so it runs on its own thread and the loop simply skips
        that instance until it is re-armed.
        """
        clock = time.perf_counter  # ``monotonic`` is 15.6 ms-quantised on Windows
        workers = [worker for worker in self._workers if worker.enabled]
        for worker in workers:
            if worker.pending_reset:
                self._tick_start_reset(worker)
        period = self._tick_period(workers)
        deadline = clock() + max(0.0, self._deadline - self.clock())
        stats = BatchingStats(enabled=True)
        started = clock()
        rows_s = 0.0
        decide_s = 0.0
        next_tick = clock()
        try:
            while not self._stop.is_set():
                now = clock()
                if now >= deadline:
                    self._stopped_reason = "collection_deadline"
                    break
                if period > 0.0 and now < next_tick:
                    time.sleep(min(next_tick - now, max(0.0, deadline - now)))
                    if clock() >= deadline:
                        self._stopped_reason = "collection_deadline"
                        break

                mark = clock()
                rows = self._tick_collect_rows(workers, period=period)
                rows_s += clock() - mark
                if rows:
                    mark = clock()
                    self._tick_decide(rows, stats)
                    decide_s += clock() - mark

                if self._accepted >= self.config.target_transitions:
                    self._stopped_reason = "target_reached"
                    break
                if not any(worker.enabled for worker in workers):
                    self._stopped_reason = "instances_stopped"
                    break
                if period <= 0.0:
                    next_tick = clock()
                else:
                    next_tick += period
                    if next_tick <= clock():
                        # Overran the slot: re-phase instead of firing the missed ticks
                        # back to back, exactly as the tick experiment does.
                        next_tick = clock() + period
        finally:
            self._stop.set()
            self._last_batching = stats
            self._join_reset_threads()
            elapsed = max(1e-9, clock() - started)
            ticks = stats.batches
            if ticks:
                LOG.info(
                    "tick mode: %d tick(s) with rows in %.1fs (%.1f/s), mean rows %.1f, "
                    "forward %.1f ms/tick, frame+score pass %.1f ms/tick, submit+ack pass "
                    "%.1f ms/tick",
                    ticks,
                    elapsed,
                    ticks / elapsed,
                    stats.batch_size_sum / ticks,
                    1000.0 * stats.forward_s / ticks,
                    1000.0 * rows_s / ticks,
                    1000.0 * max(0.0, decide_s - stats.forward_s) / ticks,
                )

    def _tick_period(self, workers: Sequence[_Worker]) -> float:
        """Seconds between ticks: the wall-clock decision rate the instances imply."""
        if self.config.tick_hz is not None:
            return 1.0 / float(self.config.tick_hz)
        rates: list[float] = []
        offline = False
        for worker in workers:
            episode = worker.env.config.episode
            rate = float(episode.decisions_per_second) * float(episode.game_speed)
            if rate > 0.0:
                rates.append(rate)
            if worker.env.mode is not Mode.LIVE:
                offline = True
        if not rates or offline:
            # Mock/replay frames are produced on demand; there is no wall clock to follow,
            # so the loop runs as fast as the frame stream allows and ``decision_due`` alone
            # spaces the decisions.
            return 0.0
        return 1.0 / max(rates)

    def _tick_collect_rows(
        self, workers: Sequence[_Worker], *, period: float = 0.0
    ) -> list[tuple[_Worker, Any, Any]]:
        """Advance every instance by at most one decision, returning the rows to infer.

        An instance contributes a row when its newest frame is a due decision frame.  A
        completion that ends the episode starts a reset and contributes nothing this tick.
        """
        rows: list[tuple[_Worker, Any, Any]] = []
        generation = self._generation
        timeout_s = float(workers[0].env.config.episode.step_timeout_s) if workers else 2.0
        for worker in workers:
            if not worker.enabled or worker.resetting:
                continue
            if worker.measures.stopped_reason:
                continue
            if worker.measures.attempts >= self.config.max_steps_per_instance:
                worker.measures.stopped_reason = "max_steps_per_instance"
                continue
            env = worker.env
            # A source that stopped producing frames: complete the pending action as stale
            # so the environment's own timeout policy (truncate/raise) decides the verdict,
            # exactly as `_advance` would have after `episode.step_timeout_s`.
            if worker.pending is not None and env.data_age_s() > timeout_s:
                if self._tick_finish(worker, None, generation, fresh=False) is None:
                    continue
            read = env.latest_read()
            frame = read.frame
            if frame is None or not env.is_newer(frame):
                continue
            # When all live instances share the loop's tick rate, the tick itself is the
            # schedule (avoiding beat drops between two 33 ms grids).  When instances run at
            # mixed game speeds (e.g. a 1x window alongside 3x headless games) or ``tick_hz``
            # runs faster than an instance's own decision interval, gate that slower instance
            # with ``decision_due`` so its game-time cadence stays matched to the others.
            instance_interval = float(getattr(env, "_decision_interval_s", 0.0))
            if (
                period > 0.0
                and env.mode is Mode.LIVE
                and instance_interval > period * 1.05
                and not env.decision_due(frame)
            ):
                continue
            env.note_decision(frame)
            if worker.pending is not None:
                observation = self._tick_finish(worker, frame, generation, fresh=True)
                if observation is None:
                    continue  # the episode ended; the reset thread owns the environment
            else:
                try:
                    observation = env.build_observation(frame)
                except Exception as exc:  # noqa: BLE001 - a per-instance failure is data
                    self._disable(worker, "observation_failed", f"{type(exc).__name__}: {exc}")
                    continue
                # The action about to be submitted acts from this frame; the next reward
                # must therefore be measured from it, not from the previous decision frame.
                env.adopt_decision_frame(frame)
            if self._accepted >= self.config.target_transitions:
                # The completions above met the budget.  What was already in flight is kept
                # (overshoot), but no new action is opened.
                break
            rows.append((worker, observation, frame))
        return rows

    def _tick_finish(
        self,
        worker: _Worker,
        frame: Any,
        generation: int,
        *,
        fresh: bool,
    ) -> Any | None:
        """Score the pending action into ``frame``.  None means the episode ended."""
        pending = worker.pending
        worker.pending = None
        if pending is None:
            return None
        try:
            observation, reward, terminated, truncated, info = worker.env.complete_step(
                pending.resolved, pending.action_info, frame, fresh=fresh
            )
        except Exception as exc:  # noqa: BLE001 - a per-instance failure is data
            self._disable(worker, "step_failed", f"{type(exc).__name__}: {exc}")
            return None
        worker.collector.adopt_observation(pending.observation)
        transition = worker.collector.record_step(
            action=pending.step.action,
            reward=reward,
            next_obs=observation,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )
        self._account(worker, pending.step, transition, generation=generation)
        if terminated or truncated:
            self._tick_start_reset(worker)
            return None
        return observation

    def _tick_decide(
        self, rows: Sequence[tuple[_Worker, Any, Any]], stats: BatchingStats
    ) -> None:
        """One batched forward for every ready row, then submit and drain the acks."""
        hiddens: list[Any] = []
        for worker, _observation, _frame in rows:
            hidden = (
                worker.hidden
                if worker.hidden_episode_id == worker.collector.current_episode_id
                else None
            )
            hiddens.append(hidden)
        started = time.perf_counter()
        steps = self._tick_forward(rows, hiddens)
        stats.forward_s += time.perf_counter() - started
        stats.batches += 1
        stats.batch_size_sum += len(rows)
        stats.max_batch = max(stats.max_batch, len(rows))
        stats.requests += len(rows)

        submitted: list[tuple[_Worker, dict[str, Any], Any]] = []
        for (worker, observation, frame), step in zip(rows, steps):
            if step is None:
                continue  # refused; the worker was disabled by _tick_forward
            try:
                resolved, info, handle = worker.env.submit_action(
                    step.action, wait_ack=False
                )
            except Exception as exc:  # noqa: BLE001 - a per-instance failure is data
                self._disable(worker, "step_failed", f"{type(exc).__name__}: {exc}")
                continue
            worker.collector.adopt_observation(observation)
            worker.pending = _TickPending(
                resolved=resolved,
                action_info=info,
                handle=handle,
                step=step,
                observation=observation,
                frame=frame,
            )
            worker.hidden = getattr(step, "hidden_out", None)
            worker.hidden_episode_id = worker.collector.current_episode_id
            self.buffer.note_sample()
            submitted.append((worker, info, handle))
        if not submitted:
            return
        # Send everything first, then drain every client once: one instance's ack can never
        # stall the loop.
        for worker, _info, _handle in submitted:
            worker.env.pump_actions()
        for worker, info, handle in submitted:
            worker.env.refresh_submitted(info, handle)

    def _tick_forward(
        self, rows: Sequence[tuple[_Worker, Any, Any]], hiddens: Sequence[Any]
    ) -> list[PolicyStep | None]:
        """One forward for the whole batch, with a per-row fallback.

        A row the model refuses must not take the other instances' decisions down with it;
        the batch is retried row by row, and a row that still fails disables **its** worker.
        """
        observations = [observation for _worker, observation, _frame in rows]
        try:
            if callable(getattr(self.policy, "act_batch", None)):
                return list(self.policy.act_batch(observations, hidden=hiddens))
            return [
                self.policy.act(observation, hidden=hidden)
                for observation, hidden in zip(observations, hiddens)
            ]
        except Exception as exc:  # noqa: BLE001 - one refused row is not a batch failure
            LOG.debug("tick inference failed (%s); retrying rows individually", exc)
        steps: list[PolicyStep | None] = []
        for (worker, observation, _frame), hidden in zip(rows, hiddens):
            try:
                steps.append(self.policy.act(observation, hidden=hidden))
            except Exception as exc:  # noqa: BLE001 - a per-instance failure is data
                self._disable(worker, "policy_failed", f"{type(exc).__name__}: {exc}")
                steps.append(None)
        return steps

    def _tick_start_reset(self, worker: _Worker) -> None:
        """Re-arm ``worker`` on its own thread so the other instances keep deciding."""
        if worker.resetting:
            return
        worker.resetting = True
        worker.pending_reset = False
        worker.pending = None
        thread = threading.Thread(
            target=self._tick_reset,
            args=(worker,),
            name=f"hk-reset-{worker.instance_id}",
            daemon=True,
        )
        self._reset_threads.append(thread)
        thread.start()

    def _tick_reset(self, worker: _Worker) -> None:
        try:
            observation, _info = worker.env.reset()
        except Exception as exc:  # noqa: BLE001 - a per-instance failure is data
            self._disable(worker, "reset_failed", f"{type(exc).__name__}: {exc}")
            worker.resetting = False
            return
        worker.collector.adopt_reset(observation)
        worker.hidden = None
        worker.hidden_episode_id = None
        worker.new_episode()
        worker.reset_needed = False
        worker.cut_mid_episode = False
        worker.resetting = False

    def _join_reset_threads(self) -> None:
        """Let in-flight resets finish before the update can freeze the games."""
        deadline = time.monotonic() + self.THREAD_ABANDON_GRACE_S
        alive: list[threading.Thread] = []
        for thread in self._reset_threads:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                thread.join(remaining)
            if thread.is_alive():
                alive.append(thread)
        self._reset_threads = alive

    def _run_worker(self, worker: _Worker) -> None:
        while self._step_once(worker):
            pass

    def _boundary_reset(self, worker: _Worker) -> bool:
        """Perform ``worker``'s forced reset.  Returns False when it was disabled.

        Called from the worker's own thread and deliberately *outside* the dispatch lock: on
        the live path this blocks for a whole scene load, and holding the lock across it would
        serialise the instances again -- the very thing this indirection exists to avoid.

        A failing reset is contained like any other per-instance failure: the instance is
        disabled and the others collect without it.  If none is left, ``collect`` raises
        naming each one's error.  (``reset.on_failure`` still governs the environment's own
        behaviour -- ``raise`` surfaces here as :class:`ResetFailed` and disables *this*
        instance rather than aborting the run.)
        """
        worker.pending_reset = False
        if not worker.enabled or self._stop.is_set():
            return False
        try:
            worker.collector.reset()
        except Exception as exc:  # noqa: BLE001 - a per-instance failure is data
            self._disable(worker, "reset_failed", f"{type(exc).__name__}: {exc}")
            return False
        # The forced boundary is an episode cut with no ``done`` transition, so nothing in
        # the step loop would otherwise clear the recurrent state.
        worker.hidden = None
        worker.hidden_episode_id = None
        return True

    def _step_once(self, worker: _Worker) -> bool:
        """Take one step for ``worker``.  Returns False when it should stop."""
        if worker.pending_reset and not self._boundary_reset(worker):
            return False
        with self._lock:
            if self._stop.is_set() or not worker.enabled:
                return False
            if self._accepted >= self.config.target_transitions:
                # Dispatch stops here.  In-flight actions in other workers still finish;
                # whatever they add is overshoot and is kept.
                self._stopped_reason = "target_reached"
                self._stop.set()
                return False
            if self.clock() >= self._deadline:
                self._stopped_reason = "collection_deadline"
                self._stop.set()
                return False
            if worker.measures.attempts >= self.config.max_steps_per_instance:
                worker.measures.stopped_reason = "max_steps_per_instance"
                return False
            if self.policy.policy_version != self._policy_version:
                raise RolloutCollectionError(
                    f"the policy version changed mid-rollout "
                    f"({self._policy_version} -> {self.policy.policy_version}); a rollout must "
                    "be collected under one fixed policy version"
                )
            observation = worker.collector.current_observation
            episode_id = worker.collector.current_episode_id
            generation = self._generation
            batcher = self._batcher

        if observation is None:
            self._disable(worker, "no_observation", "the instance produced no observation")
            return False

        recurrent = bool(getattr(self.policy, "is_recurrent", False))
        hidden = None
        if recurrent and worker.hidden_episode_id == episode_id:
            hidden = worker.hidden
        try:
            if batcher is not None:
                step = batcher.act(observation, hidden)
            elif recurrent:
                step = self.policy.act(observation, hidden=hidden)
            else:
                step = self.policy.act(observation)
        except (BatcherClosed, BatcherTimeout):
            # Shutdown/deadline cancellation is not a policy failure; the worker is not
            # disabled.  The next rollout starts a fresh thread for it.
            return False
        except Exception as exc:  # noqa: BLE001 - a per-instance failure is data
            self._disable(worker, "policy_failed", f"{type(exc).__name__}: {exc}")
            return False
        with self._lock:
            # An abandoned worker from the previous rollout may finish after the next
            # ``begin_rollout`` has cleared the hidden state and the buffer.  Drop its row
            # then; in-flight steps of the *current* rollout still count as overshoot.
            if generation != self._generation or not worker.enabled:
                return False
            if recurrent:
                # Advance the chain immediately, even when the transition is later dropped:
                # the policy did run on this observation, so the next action continues here.
                worker.hidden = getattr(step, "hidden_out", None)
                worker.hidden_episode_id = episode_id
            self.buffer.note_sample()

        try:
            transition = worker.collector.collect(step.action)
        except Exception as exc:  # noqa: BLE001 - a per-instance failure is data
            self._disable(worker, "step_failed", f"{type(exc).__name__}: {exc}")
            return False

        self._account(worker, step, transition, generation=generation)
        return True

    # ------------------------------------------------------------------ accounting
    def _account(
        self,
        worker: _Worker,
        step: PolicyStep,
        transition: Transition,
        *,
        generation: int,
    ) -> None:
        info: Mapping[str, Any] = worker.collector.last_info or {}
        action = dict(info.get("action") or {})
        episode = dict(info.get("episode") or {})
        identity = (transition.env_id, int(transition.episode_id), int(transition.step_id))
        fresh = bool(info.get("observation_is_new", True))
        stage = action.get("stage")
        ack = action.get("ack_status")
        timed_out = bool(action.get("timed_out")) or stage == "timed_out"
        rejected = ack == "rejected" or stage == "rejected"
        cancelled = ack == "cancelled" or stage == "cancelled"
        failed = bool(action.get("failed")) or stage == "failed" or ack == "error"

        with self._lock:
            if generation != self._generation:
                # This row belongs to a rollout that has already been finalised.
                return
            measures = worker.measures
            measures.attempts += 1
            self._attempts += 1
            measures.timed_out += int(timed_out)
            measures.rejected += int(rejected)
            measures.cancelled += int(cancelled)
            measures.failed += int(failed)

            rejected_reason: str | None = None
            is_duplicate = identity in self._identities
            if is_duplicate:
                rejected_reason = "duplicate"
                measures.duplicates += 1
            elif self.config.drop_stale_transitions and not fresh:
                rejected_reason = "stale"
                measures.stale += 1
            elif self.config.drop_failed_actions and (
                timed_out or rejected or cancelled or failed
            ):
                rejected_reason = "failed_action"

            if rejected_reason is None:
                self.buffer.add(
                    transition,
                    log_prob=step.log_prob,
                    value=step.value,
                    hidden_in=getattr(step, "hidden_in", None),
                    hidden_out=getattr(step, "hidden_out", None),
                )
                self._identities.add(identity)
                self._accepted += 1
                measures.accepted += 1
                measures.completed += 1
                self._accumulate_reward(info.get("reward"))
            else:
                measures.discarded += 1
                if transition.done:
                    # The environment ended this episode on a step we chose to drop (e.g. a
                    # stale timeout truncation).  Mark the preceding accepted row of the
                    # same episode as a boundary so GAE never raises or chains advantages
                    # across into the next episode.
                    self.buffer.mark_episode_boundary(
                        transition.env_id, int(transition.episode_id)
                    )

            self._track_episode(worker, transition, info, episode, count_damage=not is_duplicate)

    def _accumulate_reward(self, reward: Any) -> None:
        """Sum the environment's own per-step reward components over the accepted steps."""
        if not isinstance(reward, Mapping):
            return
        self._reward_steps += 1
        for key, value in flatten_mapping(reward).items():
            self._reward_totals[key] = self._reward_totals.get(key, 0.0) + float(value)

    def _track_episode(
        self,
        worker: _Worker,
        transition: Transition,
        info: Mapping[str, Any],
        episode: Mapping[str, Any],
        *,
        count_damage: bool = True,
    ) -> None:
        measures = worker.measures
        worker.episode_id = int(transition.episode_id)
        worker.episode_decisions += 1
        worker.episode_return += float(transition.reward)
        if count_damage:
            worker.episode_boss_hp_decrease += _raw_damage_dealt(info.get("reward"))
        frame_id = info.get("frame_id")
        if isinstance(frame_id, int):
            if worker.episode_start_frame is None:
                worker.episode_start_frame = frame_id
            worker.episode_last_frame = frame_id
        if episode.get("boss_defeated"):
            worker.episode_boss_defeated = True
        if episode.get("player_dead"):
            worker.episode_player_dead = True
        # The environment reports the episode's running hit count, so assign rather than add.
        worker.episode_player_hits = int(episode.get("player_hits") or 0)

        # A done step means the environment already re-armed itself; anything else leaves the
        # instance inside an unfinished episode.
        worker.reset_needed = not transition.done
        worker.cut_mid_episode = not transition.done

        if transition.done:
            self._episodes.append(
                EpisodeRecord(
                    instance_id=worker.instance_id,
                    episode_id=int(transition.episode_id),
                    decisions=worker.episode_decisions,
                    frames=worker.frame_span,
                    total_reward=worker.episode_return,
                    terminated=bool(transition.terminated),
                    truncated=bool(transition.truncated),
                    reason=str(episode.get("reason") or ""),
                    boss_defeated=worker.episode_boss_defeated,
                    player_dead=worker.episode_player_dead,
                    boss_hp_decrease=worker.episode_boss_hp_decrease,
                    player_hits=worker.episode_player_hits,
                )
            )
            measures.episodes_finished += 1
            worker.new_episode()

    def _disable(self, worker: _Worker, reason: str, message: str) -> None:
        LOG.warning("instance %s disabled (%s): %s", worker.instance_id, reason, message)
        with self._lock:
            worker.enabled = False
            worker.error = message
            worker.measures.healthy = False
            worker.measures.error = message
            worker.measures.stopped_reason = reason

    # ------------------------------------------------------------------ finalise
    def _finalise(self, duration: float) -> RolloutMeasures:
        unfinished: list[UnfinishedEpisode] = []
        forced_resets = 0
        preserve = bool(self.config.preserve_episodes_across_rollouts)
        for worker in self._workers:
            # Only an *enabled* instance is actually reset (or carried over) at the boundary;
            # a disabled one is left alone, so it is not counted and not reported here.
            if not worker.enabled or not worker.cut_mid_episode or worker.episode_decisions == 0:
                continue
            if not preserve:
                worker.measures.forced_resets = 1
                forced_resets += 1
            unfinished.append(
                UnfinishedEpisode(
                    instance_id=worker.instance_id,
                    episode_id=worker.episode_id,
                    decisions=worker.episode_decisions,
                    frames=worker.frame_span,
                    total_reward=worker.episode_return,
                    boss_defeated=worker.episode_boss_defeated,
                    player_dead=worker.episode_player_dead,
                    boss_hp_decrease=worker.episode_boss_hp_decrease,
                    forced_reset=not preserve,
                )
            )
        return RolloutMeasures(
            rollout_index=self._rollout_index,
            policy_version=self._policy_version,
            target_transitions=self.config.target_transitions,
            accepted_transitions=len(self.buffer),
            samples=self.buffer.samples_taken,
            attempts=self._attempts,
            duration_s=duration,
            stopped_reason=self._stopped_reason,
            forced_resets=forced_resets,
            instances={w.instance_id: w.measures for w in self._workers},
            episodes=list(self._episodes),
            unfinished=unfinished,
            healthy_instances=sum(1 for w in self._workers if w.enabled),
            reward_terms=(
                {key: value / self._reward_steps for key, value in self._reward_totals.items()}
                if self._reward_steps
                else {}
            ),
            batching=self._last_batching,
        )
