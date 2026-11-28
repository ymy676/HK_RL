"""The unit of experience: one transition.

A :class:`Transition` is the whole of what a learner consumes for one environment step.
It carries the current and next structured observations, the action, the reward, the
Gymnasium ``terminated``/``truncated`` flags, and three identifiers that let several
environments and episodes be mixed in one batch without losing track of which is which:

* ``env_id``     -- which environment produced it;
* ``episode_id`` -- which episode within that environment;
* ``step_id``    -- the step index within that episode.

There is deliberately **no** duration, no rejected/timeout/cancelled counters and no
termination-reason field here: the brief excludes them, and anything a learner needs from
those already arrives through ``terminated``/``truncated`` and ``info`` at collection time.

This module knows nothing about Gymnasium, files or the game -- it is a plain data
container plus a stacking helper, so it can outlive any particular algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = ["Transition", "Batch", "stack_observations", "freeze_observation"]


#: An observation is a mapping of array name -> ``np.ndarray`` (the environment's Dict
#: space).  Kept as a type alias so the intent is legible at call sites.
Observation = Mapping[str, np.ndarray]


def freeze_observation(observation: Observation) -> dict[str, np.ndarray]:
    """Copy an observation into a private, contiguous dict of arrays.

    The environment hands back arrays it may reuse; a stored transition must not alias
    them, so every array is copied (and kept writeable for downstream batching).
    """
    frozen: dict[str, np.ndarray] = {}
    for key, value in observation.items():
        frozen[key] = np.array(value, copy=True)
    return frozen


@dataclass(frozen=True)
class Transition:
    """One ``(obs, action, reward, next_obs, terminated, truncated)`` with identity."""

    obs: Observation
    action: np.ndarray
    reward: float
    next_obs: Observation
    terminated: bool
    truncated: bool
    env_id: str
    episode_id: int
    step_id: int

    @classmethod
    def from_step(
        cls,
        *,
        obs: Observation,
        action: Sequence[int] | np.ndarray,
        reward: float,
        next_obs: Observation,
        terminated: bool,
        truncated: bool,
        env_id: str,
        episode_id: int,
        step_id: int,
    ) -> "Transition":
        """Build a transition, copying the observations so they are safe to retain."""
        return cls(
            obs=freeze_observation(obs),
            action=np.asarray(action, dtype=np.int64).reshape(-1).copy(),
            reward=float(reward),
            next_obs=freeze_observation(next_obs),
            terminated=bool(terminated),
            truncated=bool(truncated),
            env_id=str(env_id),
            episode_id=int(episode_id),
            step_id=int(step_id),
        )

    @property
    def done(self) -> bool:
        """True when the episode ended for any reason (terminal or truncated)."""
        return self.terminated or self.truncated

    def as_dict(self) -> dict[str, Any]:
        """A JSON-friendly summary (observations summarised by shape, not contents)."""
        return {
            "env_id": self.env_id,
            "episode_id": self.episode_id,
            "step_id": self.step_id,
            "reward": self.reward,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "action": self.action.tolist(),
            "obs_shapes": {k: list(v.shape) for k, v in self.obs.items()},
            "next_obs_shapes": {k: list(v.shape) for k, v in self.next_obs.items()},
        }


def stack_observations(observations: Sequence[Observation]) -> dict[str, np.ndarray]:
    """Stack a sequence of observations into ``(B, ...)`` arrays, key by key.

    Every observation must expose the same keys and the same per-key shapes, which the
    environment's fixed-shape contract guarantees.
    """
    if not observations:
        raise ValueError("cannot stack an empty sequence of observations")
    keys = list(observations[0].keys())
    batched: dict[str, np.ndarray] = {}
    for key in keys:
        batched[key] = np.stack([np.asarray(obs[key]) for obs in observations], axis=0)
    return batched


@dataclass(frozen=True)
class Batch:
    """A sampled batch of transitions, with observations stacked along axis 0."""

    obs: dict[str, np.ndarray]
    action: np.ndarray
    reward: np.ndarray
    next_obs: dict[str, np.ndarray]
    terminated: np.ndarray
    truncated: np.ndarray
    env_id: np.ndarray
    episode_id: np.ndarray
    step_id: np.ndarray
    #: Logical buffer indices the sample came from (diagnostics / importance weights).
    indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.reward.shape[0])

    @property
    def done(self) -> np.ndarray:
        return np.logical_or(self.terminated, self.truncated)

    @classmethod
    def from_transitions(
        cls, transitions: Sequence[Transition], *, indices: np.ndarray | None = None
    ) -> "Batch":
        if not transitions:
            raise ValueError("cannot build a Batch from zero transitions")
        return cls(
            obs=stack_observations([t.obs for t in transitions]),
            action=np.stack([t.action for t in transitions], axis=0),
            reward=np.asarray([t.reward for t in transitions], dtype=np.float32),
            next_obs=stack_observations([t.next_obs for t in transitions]),
            terminated=np.asarray([t.terminated for t in transitions], dtype=bool),
            truncated=np.asarray([t.truncated for t in transitions], dtype=bool),
            env_id=np.asarray([t.env_id for t in transitions], dtype=object),
            episode_id=np.asarray([t.episode_id for t in transitions], dtype=np.int64),
            step_id=np.asarray([t.step_id for t in transitions], dtype=np.int64),
            indices=(
                np.asarray(indices, dtype=np.int64)
                if indices is not None
                else np.zeros(len(transitions), dtype=np.int64)
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "size": len(self),
            "obs_keys": sorted(self.obs),
            "env_ids": [str(x) for x in np.unique(self.env_id)],
        }
