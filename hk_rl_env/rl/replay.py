"""A fixed-capacity experience replay buffer.

Standalone and low-coupling: it stores :class:`~hk_rl_env.rl.transition.Transition`
objects and knows nothing about the environment, the game or any algorithm.  Its
guarantees:

* **Fixed capacity with FIFO overwrite** -- once full, the oldest transition is dropped.
* **Random sampling** with a configurable batch size, drawn without replacement.
* **Length query and clear.**
* **Save / restore** of the whole buffer state (contents, cursors, capacity) to a file.
* **Multi-environment mixing** -- transitions from several environments are stored
  together while ``env_id``, ``episode_id`` and ``step_id`` are preserved on every row.
* **Episode-boundary correctness** -- :meth:`sample_sequences` never stitches together
  transitions from different episodes or environments, and never bridges a gap, so a
  sequence always lies inside one episode's contiguous run.

There is deliberately no trajectory *store*: episodes are not held as first-class
objects.  Sequences, where needed, are a boundary-respecting *view* over the ring.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from .transition import Batch, Transition

__all__ = ["ReplayBuffer", "ReplayBufferError"]

#: Format version written into the buffer file so a future change is detected, not guessed.
BUFFER_FORMAT_VERSION = 1


class ReplayBufferError(RuntimeError):
    """Raised on an invalid operation (over-sampling, shape mismatch, bad file)."""


class ReplayBuffer:
    """A ring buffer of transitions, sampled at random.

    Parameters
    ----------
    capacity:
        Maximum number of transitions retained.  Must be >= 1.
    seed:
        Optional seed for the default RNG; a caller may instead pass its own ``rng`` to
        :meth:`sample` for fully explicit control.
    """

    def __init__(self, capacity: int, *, seed: int | None = None) -> None:
        if int(capacity) < 1:
            raise ReplayBufferError("capacity must be >= 1")
        self.capacity = int(capacity)
        self._buf: list[Transition | None] = [None] * self.capacity
        self._next = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)
        self._obs_keys: tuple[str, ...] | None = None
        self._action_dim: int | None = None

    # ------------------------------------------------------------------ queries
    def __len__(self) -> int:
        return self._size

    @property
    def full(self) -> bool:
        return self._size == self.capacity

    @property
    def observation_keys(self) -> tuple[str, ...]:
        return self._obs_keys or ()

    def is_empty(self) -> bool:
        return self._size == 0

    def __iter__(self) -> Iterator[Transition]:
        for i in range(self._size):
            yield self._physical(i)

    # ------------------------------------------------------------------ mutation
    def add(self, transition: Transition) -> None:
        """Append one transition, overwriting the oldest if the buffer is full."""
        self._check_shape(transition)
        self._buf[self._next] = transition
        self._next = (self._next + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def extend(self, transitions: Sequence[Transition] | Iterator[Transition]) -> int:
        """Append many transitions.  Returns how many were added."""
        count = 0
        for transition in transitions:
            self.add(transition)
            count += 1
        return count

    def clear(self) -> None:
        """Empty the buffer.  Capacity and the RNG are kept."""
        self._buf = [None] * self.capacity
        self._next = 0
        self._size = 0
        self._obs_keys = None
        self._action_dim = None

    # ------------------------------------------------------------------ sampling
    def sample(self, batch_size: int, *, rng: np.random.Generator | None = None) -> Batch:
        """Draw ``batch_size`` transitions uniformly, without replacement."""
        if batch_size < 1:
            raise ReplayBufferError("batch_size must be >= 1")
        if batch_size > self._size:
            raise ReplayBufferError(
                f"cannot sample {batch_size} transitions from a buffer of {self._size}"
            )
        generator = rng or self._rng
        indices = generator.choice(self._size, size=batch_size, replace=False)
        indices = np.sort(indices)  # deterministic order for a given draw
        transitions = [self._physical(int(i)) for i in indices]
        return Batch.from_transitions(transitions, indices=indices.astype(np.int64))

    def sample_sequences(
        self, seq_len: int, batch_size: int, *, rng: np.random.Generator | None = None
    ) -> Batch:
        """Draw ``batch_size`` contiguous runs of ``seq_len`` transitions.

        A run is only eligible if every transition in it shares the same ``env_id`` and
        ``episode_id`` and its ``step_id`` increases by one each step -- i.e. the run is a
        genuine slice of one episode, never a stitch across an episode boundary or an
        environment.
        """
        if seq_len < 1:
            raise ReplayBufferError("seq_len must be >= 1")
        starts = self._valid_sequence_starts(seq_len)
        if not starts:
            raise ReplayBufferError(
                f"no episode in the buffer has a contiguous run of {seq_len} transitions"
            )
        if batch_size > len(starts):
            raise ReplayBufferError(
                f"cannot draw {batch_size} sequences from {len(starts)} eligible starts"
            )
        generator = rng or self._rng
        chosen = generator.choice(len(starts), size=batch_size, replace=False)
        chosen = np.sort(chosen)
        transitions: list[Transition] = []
        indices: list[int] = []
        for k in chosen:
            start = starts[int(k)]
            for offset in range(seq_len):
                indices.append(start + offset)
                transitions.append(self._physical(start + offset))
        return Batch.from_transitions(transitions, indices=np.asarray(indices, dtype=np.int64))

    # ------------------------------------------------------------------ episode ids
    def episode_ids(self) -> dict[str, list[int]]:
        """Map each ``env_id`` present to the sorted distinct episode ids it holds."""
        out: dict[str, set[int]] = {}
        for transition in self:
            out.setdefault(transition.env_id, set()).add(transition.episode_id)
        return {env: sorted(ids) for env, ids in out.items()}

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict[str, np.ndarray]:
        """The buffer's numpy contents, in logical (oldest-first) order."""
        size = self._size
        env_ids = np.asarray([t.env_id for t in self], dtype=str)
        arrays: dict[str, np.ndarray] = {
            "action": np.stack([t.action for t in self]) if size else np.zeros((0, 0), np.int64),
            "reward": np.asarray([t.reward for t in self], dtype=np.float32),
            "terminated": np.asarray([t.terminated for t in self], dtype=bool),
            "truncated": np.asarray([t.truncated for t in self], dtype=bool),
            "env_id": env_ids,
            "episode_id": np.asarray([t.episode_id for t in self], dtype=np.int64),
            "step_id": np.asarray([t.step_id for t in self], dtype=np.int64),
        }
        for key in self._obs_keys or ():
            arrays[f"obs/{key}"] = stack_or_empty([t.obs[key] for t in self])
            arrays[f"next_obs/{key}"] = stack_or_empty([t.next_obs[key] for t in self])
        return arrays

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the buffer to ``path`` (``.npz``) atomically."""
        path = Path(path)
        meta = {
            "format": BUFFER_FORMAT_VERSION,
            "capacity": self.capacity,
            "size": self._size,
            "obs_keys": list(self._obs_keys or ()),
        }
        payload = dict(self.state_dict())
        payload["__meta__"] = np.asarray(json.dumps(meta))
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "wb") as handle:
            np.savez_compressed(handle, **payload)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: str | os.PathLike[str], *, seed: int | None = None) -> "ReplayBuffer":
        """Restore a buffer saved by :meth:`save`."""
        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["__meta__"]))
            if meta.get("format") != BUFFER_FORMAT_VERSION:
                raise ReplayBufferError(
                    f"unsupported buffer format {meta.get('format')!r} "
                    f"(this build writes {BUFFER_FORMAT_VERSION})"
                )
            capacity = int(meta["capacity"])
            size = int(meta["size"])
            obs_keys = tuple(meta["obs_keys"])
            buffer = cls(capacity, seed=seed)
            if size == 0:
                return buffer
            actions = data["action"]
            rewards = data["reward"]
            terminated = data["terminated"]
            truncated = data["truncated"]
            env_ids = data["env_id"]
            episode_ids = data["episode_id"]
            step_ids = data["step_id"]
            obs_arrays = {key: data[f"obs/{key}"] for key in obs_keys}
            next_obs_arrays = {key: data[f"next_obs/{key}"] for key in obs_keys}
            for i in range(size):
                obs = {key: np.array(obs_arrays[key][i], copy=True) for key in obs_keys}
                next_obs = {key: np.array(next_obs_arrays[key][i], copy=True) for key in obs_keys}
                buffer.add(
                    Transition(
                        obs=obs,
                        action=np.array(actions[i], copy=True),
                        reward=float(rewards[i]),
                        next_obs=next_obs,
                        terminated=bool(terminated[i]),
                        truncated=bool(truncated[i]),
                        env_id=str(env_ids[i]),
                        episode_id=int(episode_ids[i]),
                        step_id=int(step_ids[i]),
                    )
                )
            return buffer

    def summary(self) -> dict[str, object]:
        return {
            "capacity": self.capacity,
            "size": self._size,
            "full": self.full,
            "episodes": {env: len(ids) for env, ids in self.episode_ids().items()},
            "observation_keys": list(self._obs_keys or ()),
        }

    # ------------------------------------------------------------------ internals
    def _physical(self, logical_index: int) -> Transition:
        physical = (self._next - self._size + logical_index) % self.capacity
        transition = self._buf[physical]
        assert transition is not None  # invariant: 0 <= logical_index < size
        return transition

    def _check_shape(self, transition: Transition) -> None:
        keys = tuple(transition.obs.keys())
        if self._obs_keys is None:
            self._obs_keys = keys
            self._action_dim = int(transition.action.shape[0])
            return
        if keys != self._obs_keys:
            raise ReplayBufferError(
                f"observation keys {keys} do not match the buffer's {self._obs_keys}"
            )
        if int(transition.action.shape[0]) != self._action_dim:
            raise ReplayBufferError(
                f"action length {transition.action.shape[0]} does not match "
                f"the buffer's {self._action_dim}"
            )

    def _valid_sequence_starts(self, seq_len: int) -> list[int]:
        """Logical start indices of eligible contiguous runs (see ``sample_sequences``)."""
        if seq_len > self._size:
            return []
        starts: list[int] = []
        rows = [self._physical(i) for i in range(self._size)]
        for start in range(0, self._size - seq_len + 1):
            first = rows[start]
            ok = True
            for offset in range(1, seq_len):
                prev = rows[start + offset - 1]
                cur = rows[start + offset]
                if (
                    cur.env_id != first.env_id
                    or cur.episode_id != first.episode_id
                    or cur.step_id != prev.step_id + 1
                ):
                    ok = False
                    break
            if ok:
                starts.append(start)
        return starts


def stack_or_empty(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Stack arrays, or return a ``(0,)`` array when there are none."""
    if not arrays:
        return np.zeros((0,), dtype=np.float32)
    return np.stack([np.asarray(a) for a in arrays], axis=0)
