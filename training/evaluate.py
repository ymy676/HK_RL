"""Evaluation: drive the ``eval`` instances and measure how the fight actually goes.

Evaluation exists so that "is this policy getting better?" is answered by something other
than the training reward it is being optimised against.  Two quantities are recorded, both
taken from what the environment already exposes rather than invented here:

``eval/boss_hp_decrease``
    the **total boss HP removed** across the eval run -- ``raw['damage_dealt']`` from the
    environment's own reward breakdown, in boss HP points.  A dense signal, which matters
    because a boss defeat is rare early on.

``eval/boss_defeated``
    how many eval episodes ended with a boss whose last reported HP reached zero and which
    then left ``bosses[]`` (``defeated_bosses``), i.e. what the reward manager already treats
    as a defeat.  A rare, binary signal.

Eval instances are configured with the ``eval`` role and are **never** collected into the
training rollout buffer; they run with the deterministic (argmax) action by default, outside
the rollout entirely, and their failures are contained exactly as a training instance's are.
The launcher gives that role to the rendered window when a separate process is left training,
so the visible fight is the deterministic one.  When a pass stops driving an instance its
held buttons are released: actions are level-based, and the last command would otherwise keep
the knight moving until the next pass.

With a recurrent model, each eval environment carries its own hidden state and clears it at
every ``env.reset()`` (the start of a fight and after each ``done``); the policy object itself
remains stateless.

Two runners use the same role:

:class:`EvalRunner`
    a bounded pass every ``eval.interval_updates`` updates, inside the update window.

:class:`ContinuousEvalRunner`
    one fight after another, always running, independent of the update -- what a dedicated
    window uses.  It drives the deterministic policy from its own thread(s), resets on the
    same terminal conditions as a training instance (player damage, death, step budget), and
    scores against a local copy of the policy refreshed after every published update, so the
    PPO update never races its forward passes.
"""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from hk_rl_env.envs.hk_env import HollowKnightEnv

from .config import EvalConfig
from .policy import BernoulliPolicy

__all__ = ["EvalResult", "EvalRunner", "ContinuousEvalRunner"]


@dataclass
class EvalResult:
    """One evaluation pass's measurements."""

    updates: int
    instances: tuple[str, ...]
    episodes: int
    decisions: int
    #: Total boss HP removed across the pass (``raw['damage_dealt']``), in HP points.
    boss_hp_decrease: float
    #: Eval episodes in which a boss reached zero HP and left ``bosses[]``.
    boss_defeated: int
    #: Steps the player died on, as the environment reports it.
    player_deaths: int
    total_return: float
    duration_s: float
    errors: dict[str, str] = field(default_factory=dict)
    #: Cumulative player hits (HP falls) over the episodes in this window.
    player_hits: int = 0
    #: Episodes in this window with no lost mask.
    hitless_episodes: int = 0
    #: Hitless episodes in which the boss was defeated: the target outcome.
    hitless_boss_defeated: int = 0

    @property
    def mean_return(self) -> float:
        return self.total_return / self.episodes if self.episodes else 0.0

    @property
    def mean_boss_hp_decrease(self) -> float:
        return self.boss_hp_decrease / self.episodes if self.episodes else 0.0

    @property
    def mean_episode_decisions(self) -> float:
        return self.decisions / self.episodes if self.episodes else 0.0

    @property
    def mean_player_hits(self) -> float:
        return self.player_hits / self.episodes if self.episodes else 0.0

    @property
    def hitless_rate(self) -> float:
        return self.hitless_episodes / self.episodes if self.episodes else 0.0

    def metric(self, name: str) -> float | None:
        """The value of one logged metric name (the ``eval/`` prefix is optional)."""
        return self.as_metrics().get(name if name.startswith("eval/") else f"eval/{name}")

    def as_metrics(self, *, prefix: str = "eval/") -> dict[str, float]:
        metrics: dict[str, float] = {
            f"{prefix}boss_hp_decrease": float(self.boss_hp_decrease),
            f"{prefix}boss_defeated": float(self.boss_defeated),
            f"{prefix}player_deaths": float(self.player_deaths),
            f"{prefix}mean_return": float(self.mean_return),
            f"{prefix}mean_boss_hp_decrease": float(self.mean_boss_hp_decrease),
            f"{prefix}episodes": float(self.episodes),
            f"{prefix}decisions": float(self.decisions),
            f"{prefix}mean_episode_decisions": float(self.mean_episode_decisions),
            f"{prefix}mean_player_hits": float(self.mean_player_hits),
            f"{prefix}hitless_rate": float(self.hitless_rate),
            f"{prefix}hitless_boss_defeated": float(self.hitless_boss_defeated),
            f"{prefix}instances": float(len(self.instances)),
            f"{prefix}errors": float(len(self.errors)),
            f"{prefix}duration_s": float(self.duration_s),
        }
        return metrics

    def as_dict(self) -> dict[str, Any]:
        return {
            "updates": self.updates,
            "instances": list(self.instances),
            "episodes": self.episodes,
            "decisions": self.decisions,
            "boss_hp_decrease": self.boss_hp_decrease,
            "boss_defeated": self.boss_defeated,
            "player_deaths": self.player_deaths,
            "total_return": self.total_return,
            "mean_return": self.mean_return,
            "mean_player_hits": self.mean_player_hits,
            "hitless_rate": self.hitless_rate,
            "hitless_episodes": self.hitless_episodes,
            "hitless_boss_defeated": self.hitless_boss_defeated,
            "duration_s": self.duration_s,
            "errors": dict(self.errors),
        }


def _release_actions(env: HollowKnightEnv, reason: str = "eval_stop") -> None:
    """Let go of every held button on an eval instance.

    Actions are level-based, so the last command stays held until another clears it.  Between
    passes, and when a continuous runner stops, that would keep the knight moving -- and in a
    live fight, dying -- with nobody driving it.  Release is a display concern only: a failure
    must never lose the metrics.
    """
    release = getattr(getattr(env, "action_client", None), "release_all", None)
    if release is None:
        return
    try:
        release(reason=reason)
    except Exception:  # noqa: BLE001 - a release failure is not an eval failure
        pass


def _act(policy: Any, observation: Any, *, deterministic: bool, hidden: Any) -> Any:
    """Call ``act`` with hidden state only when the policy is recurrent.

    Stub policies in tests have no ``is_recurrent`` and no ``hidden`` parameter; a real
    non-recurrent policy accepts it but does not need it.  Guarding here keeps both working.
    """
    if getattr(policy, "is_recurrent", False):
        return policy.act(observation, deterministic=deterministic, hidden=hidden)
    return policy.act(observation, deterministic=deterministic)


class EvalRunner:
    """Drives the evaluation environments for one pass, with the deterministic policy."""

    def __init__(
        self,
        envs: Sequence[HollowKnightEnv],
        policy: BernoulliPolicy,
        *,
        config: EvalConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.envs = list(envs)
        self.policy = policy
        self.config = config or EvalConfig()
        self.config.validate()
        self.clock = clock

    def run(self, *, updates: int = 0) -> EvalResult:
        """One evaluation pass over every eval instance.

        Each instance is reset, then driven for ``config.steps`` decisions; a `done` verdict
        starts a fresh episode and keeps counting, so the pass measures whole episodes and
        whatever the sampled action budget allows.  An instance that raises is recorded in
        ``errors`` and skipped -- one broken eval instance does not lose the others' numbers.
        When the pass stops driving an instance, every held button is released so an instance
        that is also a visible window does not keep playing until the next pass.
        """
        start = self.clock()
        episodes = 0
        decisions = 0
        boss_hp_decrease = 0.0
        boss_defeated = 0
        player_deaths = 0
        player_hits = 0
        hitless_episodes = 0
        hitless_boss_defeated = 0
        total_return = 0.0
        errors: dict[str, str] = {}
        instance_ids: list[str] = []

        for env in self.envs:
            instance_ids.append(env.instance_id)
            try:
                observation, _info = env.reset()
            except Exception as exc:  # noqa: BLE001 - eval failure is data, not a crash
                errors[env.instance_id] = f"reset failed: {type(exc).__name__}: {exc}"
                continue
            hidden = None
            episode_hits = 0
            episode_open = True
            try:
                for _ in range(self.config.steps):
                    try:
                        step = _act(
                            self.policy,
                            observation,
                            deterministic=self.config.deterministic,
                            hidden=hidden,
                        )
                        hidden = getattr(step, "hidden_out", None)
                        observation, reward, terminated, truncated, info = env.step(
                            step.action
                        )
                    except Exception as exc:  # noqa: BLE001
                        errors[env.instance_id] = f"{type(exc).__name__}: {exc}"
                        episode_open = False
                        break
                    decisions += 1
                    episode_open = True
                    total_return += float(reward)
                    breakdown = info.get("reward") or {}
                    raw = breakdown.get("raw") or {}
                    damage = raw.get("damage_dealt")
                    if isinstance(damage, (int, float)):
                        boss_hp_decrease += float(damage)
                    episode_hits = int(
                        (info.get("episode") or {}).get("player_hits") or 0
                    )
                    if terminated or truncated:
                        defeated = bool(
                            breakdown.get("defeated_bosses")
                            or (info.get("episode") or {}).get("boss_defeated")
                        )
                        episodes += 1
                        if defeated:
                            boss_defeated += 1
                        if (info.get("episode") or {}).get("player_dead"):
                            player_deaths += 1
                        player_hits += episode_hits
                        if episode_hits == 0:
                            hitless_episodes += 1
                            if defeated:
                                hitless_boss_defeated += 1
                        episode_hits = 0
                        episode_open = False
                        try:
                            observation, _info = env.reset()
                            hidden = None
                        except Exception as exc:  # noqa: BLE001
                            errors[env.instance_id] = (
                                f"reset failed: {type(exc).__name__}: {exc}"
                            )
                            break
                if episode_open:
                    # The budget ran out mid-episode: count it, because its damage already did.
                    episodes += 1
                    player_hits += episode_hits
                    if episode_hits == 0:
                        hitless_episodes += 1
            finally:
                _release_actions(env, reason="eval_pass_end")

        return EvalResult(
            updates=int(updates),
            instances=tuple(instance_ids),
            episodes=episodes,
            decisions=decisions,
            boss_hp_decrease=boss_hp_decrease,
            boss_defeated=boss_defeated,
            player_deaths=player_deaths,
            player_hits=player_hits,
            hitless_episodes=hitless_episodes,
            hitless_boss_defeated=hitless_boss_defeated,
            total_return=total_return,
            duration_s=max(0.0, self.clock() - start),
            errors=errors,
        )

    def start(self) -> None:
        """Nothing to start: a pass runs synchronously inside the update window."""

    def sync_policy(self, model: Any) -> None:
        """Nothing to sync: a pass scores with the trainer's live policy."""

    def collect(self, *, updates: int = 0) -> EvalResult:
        """One call's worth of evaluation.  A pass ignores ``updates`` except to label it."""
        return self.run(updates=updates)

    def close(self) -> None:
        for env in self.envs:
            try:
                env.close()
            except Exception:  # noqa: BLE001 - close must not raise
                pass


class ContinuousEvalRunner:
    """Drive the eval instances continuously: one fight after another, never a pass.

    A windowed eval instance is a person's view of the run, so it should not sit idle between
    passes or be restarted on the update cadence.  This runner gives each instance its own
    thread, drives it with the deterministic policy, and resets it on exactly the terminal
    conditions a training instance uses (player damage, death, the step budget) -- so fights
    follow each other the way they do in training, without contributing a transition.

    The trainer's model is mutated by every PPO update, so this runner never reads it.  It
    owns a deep copy, refreshed by :meth:`sync_policy` after each published update, and reads
    it under a lock.  The window therefore shows the last *published* policy, which is the
    right one to show, and the update never races a forward pass.

    :meth:`snapshot` returns and resets the counters accumulated since the previous snapshot;
    ``interval_updates`` controls that logging cadence, not when the fights happen.
    """

    #: Back-off after a failed reset/step, so a dead game cannot spin the thread.
    RETRY_S = 1.0

    def __init__(
        self,
        envs: Sequence[HollowKnightEnv],
        policy: BernoulliPolicy,
        *,
        config: EvalConfig | None = None,
        device: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.envs = list(envs)
        self.policy = policy
        self.config = config or EvalConfig()
        self.config.validate()
        self.clock = clock
        self._lock = threading.RLock()
        self._eval_model = copy.deepcopy(policy.model)
        eval_device = policy.device if device is None else device
        self._eval_model.to(eval_device)
        self._eval_model.eval()
        self._eval_policy = BernoulliPolicy(
            self._eval_model,
            device=eval_device,
            logit_clamp=policy.logit_clamp,
            mask_noop=getattr(policy, "mask_noop", False),
        )
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._started = False
        self._last_snapshot = clock()
        self._episodes = 0
        self._decisions = 0
        self._boss_hp_decrease = 0.0
        self._boss_defeated = 0
        self._player_deaths = 0
        self._player_hits = 0
        self._hitless_episodes = 0
        self._hitless_boss_defeated = 0
        self._total_return = 0.0
        self._errors: dict[str, str] = {}

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Start one driving thread per eval instance.  Idempotent."""
        if self._started or not self.envs:
            return
        self._started = True
        for env in self.envs:
            thread = threading.Thread(
                target=self._drive,
                args=(env,),
                name=f"eval-{env.instance_id}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)

    def sync_policy(self, model: Any) -> None:
        """Refresh the local policy copy from the trainer's just-published weights."""
        state = model.state_dict()
        with self._lock:
            self._eval_model.load_state_dict(state)

    def close(self) -> None:
        """Stop the fight loop, then release and close every eval environment."""
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=5.0)
        self._threads.clear()
        for env in self.envs:
            _release_actions(env)
            try:
                env.close()
            except Exception:  # noqa: BLE001 - close must not raise
                pass

    # -------------------------------------------------------------- the loop
    def _drive(self, env: HollowKnightEnv) -> None:
        observation = None
        hidden = None
        while not self._stop.is_set():
            try:
                if observation is None:
                    observation, _info = env.reset()
                    hidden = None
                with self._lock:
                    step = _act(
                        self._eval_policy,
                        observation,
                        deterministic=self.config.deterministic,
                        hidden=hidden,
                    )
                hidden = getattr(step, "hidden_out", None)
                observation, reward, terminated, truncated, info = env.step(step.action)
                done = bool(terminated or truncated)
                with self._lock:
                    self._record(env.instance_id, info, float(reward), done=done)
                if done:
                    observation = None
                    hidden = None
            except Exception as exc:  # noqa: BLE001 - one failed fight is data
                _release_actions(env)
                with self._lock:
                    self._errors[env.instance_id] = f"{type(exc).__name__}: {exc}"
                observation = None
                hidden = None
                if self._stop.wait(self.RETRY_S):
                    break

    def _record(
        self, instance_id: str, info: Mapping[str, Any], reward: float, *, done: bool
    ) -> None:
        self._decisions += 1
        self._total_return += reward
        self._errors.pop(instance_id, None)
        breakdown = info.get("reward") or {}
        raw = breakdown.get("raw") or {}
        damage = raw.get("damage_dealt")
        if isinstance(damage, (int, float)):
            self._boss_hp_decrease += float(damage)
        if done:
            self._episodes += 1
            defeated = bool(
                breakdown.get("defeated_bosses")
                or (info.get("episode") or {}).get("boss_defeated")
            )
            if defeated:
                self._boss_defeated += 1
            if (info.get("episode") or {}).get("player_dead"):
                self._player_deaths += 1
            hits = int((info.get("episode") or {}).get("player_hits") or 0)
            self._player_hits += hits
            if hits == 0:
                self._hitless_episodes += 1
                if defeated:
                    self._hitless_boss_defeated += 1

    # -------------------------------------------------------------- metrics
    def snapshot(self, *, updates: int = 0) -> EvalResult:
        """The counters since the previous snapshot, without pausing the fight loop."""
        now = self.clock()
        with self._lock:
            result = EvalResult(
                updates=int(updates),
                instances=tuple(env.instance_id for env in self.envs),
                episodes=self._episodes,
                decisions=self._decisions,
                boss_hp_decrease=self._boss_hp_decrease,
                boss_defeated=self._boss_defeated,
                player_deaths=self._player_deaths,
                player_hits=self._player_hits,
                hitless_episodes=self._hitless_episodes,
                hitless_boss_defeated=self._hitless_boss_defeated,
                total_return=self._total_return,
                duration_s=max(0.0, now - self._last_snapshot),
                errors=dict(self._errors),
            )
            self._episodes = 0
            self._decisions = 0
            self._boss_hp_decrease = 0.0
            self._boss_defeated = 0
            self._player_deaths = 0
            self._player_hits = 0
            self._hitless_episodes = 0
            self._hitless_boss_defeated = 0
            self._total_return = 0.0
            self._last_snapshot = now
        return result

    def collect(self, *, updates: int = 0) -> EvalResult:
        """One logging window's worth of evaluation (the shared runner interface)."""
        return self.snapshot(updates=updates)
