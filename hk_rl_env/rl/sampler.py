"""Rollout collection: drive environments and turn their steps into transitions.

A :class:`TransitionCollector` wraps exactly one environment and stamps every transition it
produces with that environment's ``env_id`` and a running ``episode_id`` / ``step_id``.  A
collector is the only place that decides where one episode ends and the next begins: it
bumps ``episode_id`` and resets ``step_id`` on the environment's own ``terminated`` /
``truncated`` signal, so episode boundaries in the buffer reflect the environment's, never
an inferred guess about the data.

Because every collector owns its own environment, results are naturally isolated: running
several collectors in parallel (each on its own thread) cannot cross-contaminate state,
and the ``env_id`` on every transition is what keeps the merged stream traceable.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .transition import Transition

__all__ = [
    "RolloutStats",
    "TransitionCollector",
    "collect_transitions",
    "collect_parallel",
    "round_robin_action",
]

#: ``action_fn(collector, step_index) -> action``.
ActionFn = Callable[["TransitionCollector", int], Any]


@dataclass
class RolloutStats:
    """What one collector produced over a rollout."""

    env_id: str
    transitions: int = 0
    episodes: int = 0
    total_reward: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "env_id": self.env_id,
            "transitions": self.transitions,
            "episodes": self.episodes,
            "total_reward": self.total_reward,
        }


def round_robin_action(dim: int, cursor: int) -> np.ndarray:
    """A deterministic one-button-at-a-time action, for reproducible offline rollouts."""
    vector = np.zeros(dim, dtype=np.int64)
    vector[cursor % dim] = 1
    return vector


class TransitionCollector:
    """Drives one environment and yields :class:`Transition` objects with identity.

    Parameters
    ----------
    env:
        A Gymnasium-style environment returning the standard five-tuple from ``step``
        (a :class:`~hk_rl_env.envs.hk_env.HollowKnightEnv` fits).
    env_id:
        Overrides the id taken from the environment; useful when the same environment is
        wrapped under several logical ids.
    """

    def __init__(self, env: Any, *, env_id: str | None = None, action_dim: int | None = None) -> None:
        self.env = env
        self.env_id = env_id or self._infer_env_id(env)
        self._action_dim = action_dim if action_dim is not None else self._infer_action_dim(env)
        self._episode_id = 0
        self._step_id = 0
        self._last_obs: Mapping[str, np.ndarray] | None = None
        self._last_info: Mapping[str, Any] = {}
        self._started = False

    # ------------------------------------------------------------------ accessors
    @property
    def current_observation(self) -> Mapping[str, np.ndarray] | None:
        """The observation the next :meth:`collect` will act from.

        ``None`` before the first :meth:`reset`.  Exposed so a caller that picks actions
        (a policy) can see the state its action is chosen from without reaching into the
        collector's internals.
        """
        return self._last_obs

    @property
    def last_info(self) -> Mapping[str, Any]:
        """The ``info`` mapping the environment returned from the most recent ``collect``.

        ``{}`` before the first step.  The transition itself deliberately carries no
        diagnostics (:mod:`~hk_rl_env.rl.transition`), so this is how a caller reads
        ``observation_is_new``, the action lifecycle and the episode verdict of the step
        that produced the transition it was just handed.

        On a terminal step this is still that step's ``info``, not the reset that
        :meth:`collect` performed afterwards: the caller needs the episode verdict and the
        terminal reward/acknowledgement, which the reset's own ``info`` does not describe.
        """
        return self._last_info

    @property
    def current_episode_id(self) -> int:
        """The episode id the next :meth:`collect` will stamp.

        A genuine terminal's auto-reset has already advanced it, so after a ``done`` step
        this is the *new* episode's id while the transition just returned belongs to the
        old episode.  A recurrent caller compares it to the id it last acted under to know
        when its hidden state must start from zero.
        """
        return int(self._episode_id)

    # ------------------------------------------------------------------ lifecycle
    def reset(self, *, seed: int | None = None) -> Mapping[str, np.ndarray]:
        """Begin a new episode.  Increments the episode id and clears the step id."""
        observation, _info = self.env.reset(seed=seed)
        self._episode_id += 1
        self._step_id = 0
        self._last_obs = observation
        self._last_info = {}
        self._started = True
        return observation

    def collect(self, action: Any) -> Transition:
        """Step the environment once and return the resulting transition.

        On ``terminated``/``truncated`` the environment is reset so the next ``collect``
        starts a fresh episode; the returned transition still belongs to the episode that
        just ended.
        """
        if not self._started or self._last_obs is None:
            self.reset()
        prev_obs = self._last_obs
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._last_info = info
        transition = Transition.from_step(
            obs=prev_obs,
            action=action,
            reward=reward,
            next_obs=observation,
            terminated=terminated,
            truncated=truncated,
            env_id=self.env_id,
            episode_id=self._episode_id,
            step_id=self._step_id,
        )
        self._step_id += 1
        self._last_obs = observation
        if terminated or truncated:
            # Re-arm for the next episode, then restore the terminal step's info: reset()
            # clears it, and the reset's info describes the new episode rather than the
            # step that produced the transition just returned.
            self.reset()
            self._last_info = info
        return transition

    # ------------------------------------------------- externally driven steps
    def adopt_observation(self, observation: Mapping[str, np.ndarray] | None) -> None:
        """Record the observation the next externally-driven action acts from.

        The tick collector builds observations from the newest frame itself (it batches
        inference for every ready instance) and only needs this class to stamp the
        resulting transition with the right episode/step identity; ``collect`` remains the
        only path that drives ``env.step``.
        """
        self._last_obs = observation

    def adopt_reset(self, observation: Mapping[str, np.ndarray] | None = None) -> None:
        """Re-arm after a reset performed outside this class (tick mode)."""
        self._last_obs = observation
        self._last_info = {}

    def record_step(
        self,
        *,
        action: Any,
        reward: float,
        next_obs: Mapping[str, np.ndarray],
        terminated: bool,
        truncated: bool,
        info: Mapping[str, Any],
    ) -> Transition:
        """Stamp a transition for one externally-driven action.

        The action acted from :meth:`adopt_observation`'s observation; this method does
        **not** step the environment.  On ``terminated``/``truncated`` the episode identity
        advances exactly as :meth:`collect` does, but the caller owns the reset (the tick
        collector performs it on its own thread, so the other instances keep deciding).
        """
        if self._last_obs is None:
            raise RuntimeError(
                f"collector {self.env_id}: record_step() needs an observation; "
                "call adopt_observation() first"
            )
        transition = Transition.from_step(
            obs=self._last_obs,
            action=action,
            reward=reward,
            next_obs=next_obs,
            terminated=terminated,
            truncated=truncated,
            env_id=self.env_id,
            episode_id=self._episode_id,
            step_id=self._step_id,
        )
        self._step_id += 1
        self._last_obs = next_obs
        self._last_info = info
        if terminated or truncated:
            self._episode_id += 1
            self._step_id = 0
            self._last_obs = None
        return transition

    # ------------------------------------------------------------------ helpers
    @property
    def action_dim(self) -> int:
        return self._action_dim

    def default_action(self, step: int) -> np.ndarray:
        return round_robin_action(self._action_dim, step)

    @staticmethod
    def _infer_env_id(env: Any) -> str:
        for attr in ("instance_id", "env_id"):
            value = getattr(env, attr, None)
            if isinstance(value, str) and value:
                return value
        config = getattr(env, "config", None)
        instance_id = getattr(config, "instance_id", None)
        return str(instance_id) if instance_id else "env"

    @staticmethod
    def _infer_action_dim(env: Any) -> int:
        space = getattr(env, "action_space", None)
        if space is not None and hasattr(space, "n"):
            n = space.n
            if isinstance(n, (list, tuple, np.ndarray)):
                return int(np.prod(n))
            return int(n)
        return 1


def collect_transitions(
    envs: Sequence[Any],
    buffer: Any | None = None,
    *,
    steps: int,
    action_fn: ActionFn | None = None,
    seed: int | None = None,
) -> dict[str, RolloutStats]:
    """Collect ``steps`` transitions from each environment, sequentially.

    Transitions are appended to ``buffer`` (when given) and returned as per-environment
    statistics.  Every environment keeps its own episode/step numbering, so the merged
    stream stays isolated and boundary-correct.
    """
    stats: dict[str, RolloutStats] = {}
    for env in envs:
        collector = TransitionCollector(env)
        collector.reset(seed=seed)
        entry = RolloutStats(env_id=collector.env_id)
        fn = action_fn or (lambda c, s: c.default_action(s))
        for step in range(steps):
            action = fn(collector, step)
            transition = collector.collect(action)
            if buffer is not None:
                buffer.add(transition)
            entry.transitions += 1
            entry.total_reward += transition.reward
            if transition.done:
                entry.episodes += 1
        stats[collector.env_id] = entry
    return stats


def collect_parallel(
    envs: Sequence[Any],
    *,
    steps: int,
    action_fn: ActionFn | None = None,
    seed: int | None = None,
    max_workers: int | None = None,
) -> dict[str, list[Transition]]:
    """Collect ``steps`` transitions from each environment concurrently.

    Each environment is driven on its own thread with its own collector, so there is no
    shared mutable state between workers.  Returns ``{env_id: [transitions]}``; merging
    into a buffer is the caller's job (the buffer itself is not thread-safe, so a single
    thread appends after the workers have finished).
    """
    fn = action_fn or (lambda c, s: c.default_action(s))

    def run(env: Any) -> tuple[str, list[Transition]]:
        collector = TransitionCollector(env)
        collector.reset(seed=seed)
        out: list[Transition] = []
        for step in range(steps):
            out.append(collector.collect(fn(collector, step)))
        return collector.env_id, out

    results: dict[str, list[Transition]] = {}
    with ThreadPoolExecutor(max_workers=max_workers or max(1, len(envs))) as pool:
        for env_id, transitions in pool.map(run, envs):
            results[env_id] = transitions
    return results
