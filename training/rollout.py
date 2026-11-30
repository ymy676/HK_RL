"""The rollout: the transitions of one sampling phase, plus GAE.

A *rollout* is a single-pass, fixed-policy batch.  It is not a replay store and not a
trajectory store: it holds one sampling phase's accepted transitions, is consumed by exactly
one PPO update, and is cleared.  Nothing here is persisted, and no episode is held as a
first-class object -- which is why :class:`ReplayBuffer` (a capacity-bounded FIFO with random
sampling and save/restore) is deliberately *not* used for it.

Every row is a :class:`~hk_rl_env.rl.transition.Transition` -- the project's existing unit of
experience, unchanged, keeping its ``env_id``/``episode_id``/``step_id`` identity.  The PPO
extras that a transition is not allowed to carry (per the brief: no duration, no counters)
live beside it, on the rollout: the log-probability and value the policy produced when the
action was taken, and the one policy version the whole rollout was collected under.

When the collecting policy is recurrent, each row also carries the hidden state it ran from
and the state it produced -- stored on the rollout, not on the ``Transition``.  The i.i.d.
``minibatches`` path is used when the model has no GRU; :meth:`RolloutBuffer.sequence_minibatches`
groups rows by episode and yields contiguous, right-padded chunks for recurrent PPO.

GAE
---
:func:`compute_gae` implements

    delta_t     = reward_t + gamma * next_value_t * (1 - terminated_t) - value_t
    advantage_t = delta_t + gamma * gae_lambda * continuation_t * advantage_(t+1)
    return_t    = advantage_t + value_t

as a pure function over arrays -- no torch, no model -- so the episode-boundary rules are
directly testable.  Rows are appended in production order across interleaved environments,
so the walk is done per ``env_id`` group, in reverse time order within each group.
``continuation_t`` encodes exactly where an advantage may flow to ``t+1``:

===================  =============================================================
case                 ``continuation_t`` / ``next_value_t``
===================  =============================================================
genuine terminal     ``0`` -- never bootstrapped, whatever the configuration
``truncated``        ``bootstrap_on_truncation``, then ``V(next_obs_t)``
last row of the      ``0`` -- the forced sampling boundary.  The env was stopped
env's group,         mid-episode and its final observation is **discarded**, so it
not ``done``         is never read and the critic gets no bootstrap
anything else        ``1`` / ``value_{t+1}`` of the same episode (verified)
===================  =============================================================

The third row is the forced-episode-reset policy the brief specifies, and it is the reason
this module never needs the discarded observation: a row whose ``next_obs`` was dropped is
precisely a row with ``continuation == 0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Collection, Iterator, Mapping, Sequence

import numpy as np
import torch

from hk_rl_env.rl.transition import Transition

from .policy import actions_to_array
from .tensors import select_observation_batch, stacked_observation_tensors

__all__ = [
    "RolloutBufferError",
    "DuplicateTransitionError",
    "RolloutBuffer",
    "RolloutBatch",
    "SequenceBatch",
    "GAEStats",
    "compute_gae",
    "StepIdentity",
]


class RolloutBufferError(RuntimeError):
    """Raised on an invalid rollout operation (bad index, missing bootstrap, ...)."""


class DuplicateTransitionError(RolloutBufferError):
    """Raised when the same ``(env_id, episode_id, step_id)`` is accepted twice.

    A retried or repeated message must not be able to insert a second transition, so this is
    a hard error rather than a silent skip: the collector already filters duplicates, and a
    duplicate reaching the buffer means one of the two layers is wrong.
    """


#: The identity of one transition within a rollout.
StepIdentity = tuple[str, int, int]


@dataclass(frozen=True)
class GAEStats:
    """What one :func:`compute_gae` call did -- returned so it can be logged and tested."""

    rows: int
    groups: int
    terminated_rows: int
    truncated_rows: int
    #: Rows whose advantage may flow to the next step (``continuation == 1``).
    continued_rows: int
    #: Rows cut because their episode was unfinished at the sampling boundary.
    boundary_rows: int
    #: Truncated rows bootstrapped from ``V(next_obs)``.
    bootstrap_rows: int
    advantage_mean: float
    advantage_std: float

    def as_dict(self) -> dict[str, float]:
        return {
            "rows": float(self.rows),
            "groups": float(self.groups),
            "terminated": float(self.terminated_rows),
            "truncated": float(self.truncated_rows),
            "continued": float(self.continued_rows),
            "boundary": float(self.boundary_rows),
            "bootstrapped": float(self.bootstrap_rows),
            "advantage_mean": float(self.advantage_mean),
            "advantage_std": float(self.advantage_std),
        }


def episode_groups(env_ids: Sequence[str]) -> list[list[int]]:
    """Logical row indices grouped by environment, each group in insertion (time) order.

    The environment id breaks the grouping; within a group the rows are already in the order
    they were produced, which is the order the collector stamps its increasing ``step_id``
    in.
    """
    order: list[str] = []
    members: dict[str, list[int]] = {}
    for index, env_id in enumerate(env_ids):
        if env_id not in members:
            members[env_id] = []
            order.append(env_id)
        members[env_id].append(index)
    return [members[env_id] for env_id in order]


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    episode_ids: np.ndarray,
    env_ids: Sequence[str],
    *,
    gamma: float,
    gae_lambda: float,
    bootstrap_on_truncation: bool = True,
    bootstrap_on_boundary: bool = False,
    boundary_indices: Collection[int] | None = None,
    next_values: Mapping[int, float] | None = None,
    normalize_advantages: bool = True,
    advantage_epsilon: float = 1.0e-8,
) -> tuple[np.ndarray, np.ndarray, GAEStats]:
    """Generalised advantage estimation over one rollout.

    Returns ``(advantages, returns, stats)``, each of length ``len(rewards)``, plus the
    :class:`GAEStats` describing which boundary rule applied where.

    ``next_values`` supplies ``V(next_obs_t)`` for the truncated rows that a caller asked to
    bootstrap.  A truncated row needing a bootstrap value that is missing raises rather than
    falling back to zero, because a silently zero bootstrap is an invented return.

    Advantages are standardised over the whole rollout when ``normalize_advantages`` is set
    (with an epsilon guard, and a refusal to divide by a zero or non-finite variance).
    """
    rewards = np.asarray(rewards, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    terminated = np.asarray(terminated, dtype=bool).reshape(-1)
    truncated = np.asarray(truncated, dtype=bool).reshape(-1)
    episode_ids = np.asarray(episode_ids, dtype=np.int64).reshape(-1)
    rows = rewards.shape[0]
    for name, array in (
        ("values", values), ("terminated", terminated), ("truncated", truncated),
        ("episode_ids", episode_ids),
    ):
        if array.shape[0] != rows:
            raise RolloutBufferError(
                f"{name} has {array.shape[0]} entries but rewards has {rows}"
            )
    if len(env_ids) != rows:
        raise RolloutBufferError(f"env_ids has {len(env_ids)} entries but there are {rows} rows")

    advantages = np.zeros(rows, dtype=np.float64)
    returns = np.zeros(rows, dtype=np.float64)
    bootstrap_rows = 0
    boundary_rows = 0
    continued = 0
    explicit_boundaries = frozenset(int(i) for i in boundary_indices) if boundary_indices else frozenset()

    for group in episode_groups([str(x) for x in env_ids]):
        running = 0.0
        for position in range(len(group) - 1, -1, -1):
            index = group[position]
            is_last = position == len(group) - 1
            if terminated[index]:
                continuation, next_value = 0.0, 0.0
            elif truncated[index]:
                if bootstrap_on_truncation:
                    if next_values is None or index not in next_values:
                        raise RolloutBufferError(
                            f"row {index} is truncated and ppo.bootstrap_on_truncation is on, "
                            "but no bootstrap value for its next observation was supplied; a "
                            "zero bootstrap would silently invent a return"
                        )
                    # Bootstrap V(next_obs) into delta, but never chain the next episode's
                    # running advantage trace across the truncation boundary.
                    continuation = 0.0
                    next_value = float(next_values[index])
                    bootstrap_rows += 1
                else:
                    continuation, next_value = 0.0, 0.0
            elif is_last or index in explicit_boundaries:
                # Sampling boundary (or an episode cut whose terminal/truncated step was
                # discarded as stale).  Never chain advantage into a later episode; when
                # ``bootstrap_on_boundary`` is enabled and V(next_obs) was supplied, use it
                # for this row's TD target so unfinished fights are not scored as deaths.
                continuation = 0.0
                if (
                    bootstrap_on_boundary
                    and next_values is not None
                    and index in next_values
                ):
                    next_value = float(next_values[index])
                    bootstrap_rows += 1
                else:
                    next_value = 0.0
                boundary_rows += 1
            else:
                following = group[position + 1]
                if episode_ids[following] != episode_ids[index]:
                    raise RolloutBufferError(
                        f"row {index} (env {env_ids[index]!r}, episode "
                        f"{int(episode_ids[index])}) is not terminal but the next row belongs "
                        f"to episode {int(episode_ids[following])}; an advantage must never "
                        "cross an episode boundary"
                    )
                continuation, next_value = 1.0, float(values[following])
            continued += int(continuation == 1.0)

            delta = (
                rewards[index]
                + gamma * next_value * (0.0 if terminated[index] else 1.0)
                - values[index]
            )
            running = delta + gamma * gae_lambda * continuation * running
            advantages[index] = running
            returns[index] = running + values[index]

    if not np.isfinite(advantages).all() or not np.isfinite(returns).all():
        raise RolloutBufferError(
            "GAE produced a non-finite advantage or return; the rollout carries a non-finite "
            "reward or value"
        )

    raw_mean = float(advantages.mean()) if rows else 0.0
    raw_std = float(advantages.std()) if rows else 0.0
    normalized = advantages
    if normalize_advantages and rows:
        std = float(advantages.std())
        if not np.isfinite(std):
            raise RolloutBufferError(
                "advantage standard deviation is not finite; refusing to normalise"
            )
        if std > advantage_epsilon:
            normalized = (advantages - raw_mean) / (std + advantage_epsilon)
        elif abs(raw_mean) > advantage_epsilon:
            # Zero variance but a non-zero mean: centring is still meaningful and safe.
            normalized = advantages - raw_mean
        else:
            normalized = np.zeros_like(advantages)

    if not np.isfinite(normalized).all():
        raise RolloutBufferError("advantage normalisation produced a non-finite value")

    stats = GAEStats(
        rows=rows,
        groups=len(episode_groups([str(x) for x in env_ids])),
        terminated_rows=int(terminated.sum()),
        truncated_rows=int(truncated.sum()),
        continued_rows=continued,
        boundary_rows=boundary_rows,
        bootstrap_rows=bootstrap_rows,
        advantage_mean=raw_mean,
        advantage_std=raw_std,
    )
    return normalized, returns, stats


@dataclass(frozen=True)
class RolloutBatch:
    """One PPO minibatch: stacked observations plus the stored policy quantities."""

    observations: dict[str, torch.Tensor]
    actions: torch.Tensor  # [B, num_actions] float32
    old_log_probs: torch.Tensor  # [B]
    old_values: torch.Tensor  # [B]
    advantages: torch.Tensor  # [B]
    returns: torch.Tensor  # [B]
    indices: np.ndarray  # logical rollout rows this minibatch drew
    #: Recurrent state for a sequence batch; ``None`` for the i.i.d. path.
    hidden_in: torch.Tensor | None = None
    #: ``[B, T]`` 1/0 mask for a sequence batch; ``None`` for the i.i.d. path.
    sequence_mask: torch.Tensor | None = None

    def __len__(self) -> int:
        return int(self.advantages.shape[0])


@dataclass(frozen=True)
class SequenceBatch:
    """One recurrent PPO minibatch: contiguous chunks of whole episodes.

    Every field carries a leading ``[C, T]`` (chunk, time) shape, right-padded to the
    longest chunk in this minibatch.  ``sequence_mask`` marks the real timesteps; padded
    positions carry zeros and must not contribute to a loss.
    """

    observations: dict[str, torch.Tensor]  # [C, T, ...]
    actions: torch.Tensor  # [C, T, num_actions] float32
    old_log_probs: torch.Tensor  # [C, T]
    old_values: torch.Tensor  # [C, T]
    advantages: torch.Tensor  # [C, T]
    returns: torch.Tensor  # [C, T]
    sequence_mask: torch.Tensor  # [C, T] float32, 1.0 = real
    hidden_in: torch.Tensor | None  # [layers, C, hidden], or None when non-recurrent
    indices: np.ndarray  # [C, T] logical rows, -1 for padding
    lengths: np.ndarray  # [C]

    def __len__(self) -> int:
        """Number of real transitions, which is what a transition budget counts."""
        return int(self.sequence_mask.sum().item())


@dataclass
class RolloutBuffer:
    """The accepted transitions of one sampling phase, with their policy quantities.

    Parameters
    ----------
    target_transitions:
        The configured global target, kept for reporting: the *actual* accepted count may
        exceed it, because in-flight actions finish after dispatch stops.
    policy_version:
        The one policy version this rollout is being collected under.  Adding a step from a
        different version raises, which is what makes "one rollout, one policy version"
        structurally true rather than a convention.
    """

    target_transitions: int = 0
    policy_version: int = 0
    _transitions: list[Transition] = field(default_factory=list, repr=False)
    _log_probs: list[float] = field(default_factory=list, repr=False)
    _values: list[float] = field(default_factory=list, repr=False)
    #: Per-row recurrent state, ``[layers, hidden]`` CPU float32, or ``None`` per row when
    #: the collecting policy was not recurrent.
    _hidden_in: list[np.ndarray | None] = field(default_factory=list, repr=False)
    _hidden_out: list[np.ndarray | None] = field(default_factory=list, repr=False)
    _identities: set[StepIdentity] = field(default_factory=set, repr=False)
    _samples: int = 0
    _advantages: np.ndarray | None = field(default=None, repr=False)
    _returns: np.ndarray | None = field(default=None, repr=False)
    _gae_stats: GAEStats | None = field(default=None, repr=False)
    _next_values: dict[int, float] = field(default_factory=dict, repr=False)
    #: Rows whose following terminal/truncated transition was discarded (e.g. a stale timeout
    #: step dropped by ``drop_stale_transitions``), so GAE treats them as episode boundaries.
    _boundary_rows: set[int] = field(default_factory=set, repr=False)

    # ------------------------------------------------------------------ contents
    def __len__(self) -> int:
        return len(self._transitions)

    def __iter__(self) -> Iterator[Transition]:
        return iter(self._transitions)

    @property
    def transitions(self) -> tuple[Transition, ...]:
        return tuple(self._transitions)

    @property
    def accepted(self) -> int:
        """How many valid transitions were accepted (may exceed ``target_transitions``)."""
        return len(self._transitions)

    @property
    def overshoot(self) -> int:
        """Accepted transitions beyond the configured target, if any."""
        return max(0, self.accepted - self.target_transitions)

    @property
    def samples_taken(self) -> int:
        """Single-sample steps the policy took while this rollout was collected."""
        return self._samples

    @property
    def identities(self) -> tuple[StepIdentity, ...]:
        return tuple(self._identities)

    def env_ids(self) -> list[str]:
        return [t.env_id for t in self._transitions]

    def counts_per_instance(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for transition in self._transitions:
            counts[transition.env_id] = counts.get(transition.env_id, 0) + 1
        return counts

    @property
    def gae_stats(self) -> GAEStats | None:
        return self._gae_stats

    # ------------------------------------------------------------------ mutation
    def add(
        self,
        transition: Transition,
        *,
        log_prob: float,
        value: float,
        hidden_in: torch.Tensor | np.ndarray | None = None,
        hidden_out: torch.Tensor | np.ndarray | None = None,
    ) -> int:
        """Accept one completed transition.  Returns its logical row index.

        ``hidden_in``/``hidden_out`` are the recurrent states for this step, ``[layers, 1,
        hidden]`` (or ``[layers, hidden]``); they are stored as detached CPU float32.  Both
        are optional so the non-recurrent path and existing callers are unchanged.
        """
        identity = (transition.env_id, int(transition.episode_id), int(transition.step_id))
        if identity in self._identities:
            raise DuplicateTransitionError(
                f"transition {identity} was already accepted by this rollout; a duplicate "
                "must never become a second row"
            )
        self._identities.add(identity)
        self._transitions.append(transition)
        self._log_probs.append(float(log_prob))
        self._values.append(float(value))
        self._hidden_in.append(self._hidden_array(hidden_in, name="hidden_in"))
        self._hidden_out.append(self._hidden_array(hidden_out, name="hidden_out"))
        return len(self._transitions) - 1

    def note_sample(self) -> None:
        """Record that the policy produced one more action for this rollout."""
        self._samples += 1

    def set_bootstrap_values(self, values: Mapping[int, float]) -> None:
        """Supply ``V(next_obs_t)`` for the truncated/boundary rows that will be bootstrapped."""
        self._next_values = {int(k): float(v) for k, v in values.items()}

    def mark_episode_boundary(self, env_id: str, episode_id: int) -> int | None:
        """Mark the last accepted row of ``(env_id, episode_id)`` as an episode boundary.

        Called when a step that ended an episode (``terminated`` or ``truncated``) was
        discarded before entering the buffer (for example, a stale timeout step dropped by
        ``drop_stale_transitions``).  Marking the preceding accepted row keeps GAE from
        raising or leaking advantages into the subsequent episode.
        """
        target_env = str(env_id)
        target_ep = int(episode_id)
        for index in range(len(self._transitions) - 1, -1, -1):
            transition = self._transitions[index]
            if str(transition.env_id) == target_env and int(transition.episode_id) == target_ep:
                if not transition.terminated and not transition.truncated:
                    self._boundary_rows.add(index)
                return index
        return None

    def clear(self) -> None:
        """Reset to an empty rollout, keeping the target and bumping nothing."""
        self._transitions.clear()
        self._log_probs.clear()
        self._values.clear()
        self._hidden_in.clear()
        self._hidden_out.clear()
        self._identities.clear()
        self._samples = 0
        self._advantages = None
        self._returns = None
        self._gae_stats = None
        self._next_values = {}
        self._boundary_rows.clear()

    # ------------------------------------------------------------------ GAE
    def compute_gae(
        self,
        *,
        gamma: float,
        gae_lambda: float,
        bootstrap_on_truncation: bool = True,
        bootstrap_on_boundary: bool = False,
        normalize_advantages: bool = True,
        advantage_epsilon: float = 1.0e-8,
    ) -> GAEStats:
        """Compute and store advantages and returns over the accepted rows."""
        if not self._transitions:
            raise RolloutBufferError("cannot compute GAE for an empty rollout")
        advantages, returns, stats = compute_gae(
            rewards=np.asarray([t.reward for t in self._transitions], dtype=np.float64),
            values=np.asarray(self._values, dtype=np.float64),
            terminated=np.asarray([t.terminated for t in self._transitions], dtype=bool),
            truncated=np.asarray([t.truncated for t in self._transitions], dtype=bool),
            episode_ids=np.asarray([t.episode_id for t in self._transitions], dtype=np.int64),
            env_ids=self.env_ids(),
            gamma=gamma,
            gae_lambda=gae_lambda,
            bootstrap_on_truncation=bootstrap_on_truncation,
            bootstrap_on_boundary=bootstrap_on_boundary,
            boundary_indices=self._boundary_rows,
            next_values=self._next_values,
            normalize_advantages=normalize_advantages,
            advantage_epsilon=advantage_epsilon,
        )
        self._advantages = advantages
        self._returns = returns
        self._gae_stats = stats
        return stats

    @property
    def advantages(self) -> np.ndarray:
        if self._advantages is None:
            raise RolloutBufferError("compute_gae has not been called for this rollout")
        return self._advantages

    @property
    def returns(self) -> np.ndarray:
        if self._returns is None:
            raise RolloutBufferError("compute_gae has not been called for this rollout")
        return self._returns

    @property
    def values(self) -> np.ndarray:
        return np.asarray(self._values, dtype=np.float64)

    @property
    def log_probs(self) -> np.ndarray:
        return np.asarray(self._log_probs, dtype=np.float64)

    def rows_needing_bootstrap(
        self, *, enabled: bool = True, include_boundary: bool = False
    ) -> list[int]:
        """Row indices that need ``V(next_obs)``.

        When ``enabled`` is True, genuinely truncated rows are included.  When
        ``include_boundary`` is True, each environment's last unfinished row (and any
        explicitly marked boundary row whose ``next_obs`` is present) is also included so
        rollout cuts can bootstrap from ``V(next_obs)`` instead of scoring as zero.
        """
        rows: set[int] = set()
        if enabled:
            for index, transition in enumerate(self._transitions):
                if transition.truncated and not transition.terminated:
                    rows.add(index)
        if include_boundary and self._transitions:
            candidate_boundaries = set(self._boundary_rows)
            for group in episode_groups(self.env_ids()):
                if group:
                    candidate_boundaries.add(group[-1])
            for index in candidate_boundaries:
                transition = self._transitions[index]
                if (
                    not transition.terminated
                    and not transition.truncated
                    and bool(transition.next_obs)
                ):
                    rows.add(index)
        return sorted(rows)

    # ------------------------------------------------------------------ batching
    def tensor_batch(
        self, *, keys: Sequence[str] | None = None, device: torch.device | str = "cpu"
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """``(observations, policy)`` as tensor batches, both on ``device``.

        ``observations`` is the stacked observation the critic and actor read; ``policy``
        holds ``action``/``old_log_prob``/``old_value``/``advantage``/``return``.
        """
        if self._advantages is None:
            raise RolloutBufferError("compute_gae has not been called for this rollout")
        target = torch.device(device)
        observations = {
            key: value.to(target)
            for key, value in stacked_observation_tensors(
                [t.obs for t in self._transitions], keys=keys
            ).items()
        }
        policy = {
            "action": torch.as_tensor(
                actions_to_array([t.action for t in self._transitions]), dtype=torch.float32
            ).to(target),
            "old_log_prob": torch.as_tensor(self.log_probs, dtype=torch.float32).to(target),
            "old_value": torch.as_tensor(self.values, dtype=torch.float32).to(target),
            "advantage": torch.as_tensor(self.advantages, dtype=torch.float32).to(target),
            "return": torch.as_tensor(self.returns, dtype=torch.float32).to(target),
        }
        return observations, policy

    def minibatches(
        self,
        size: int,
        *,
        rng: np.random.Generator,
        device: torch.device | str = "cpu",
        keys: Sequence[str] | None = None,
    ) -> Iterator[RolloutBatch]:
        """One epoch's minibatches: a fresh permutation, last short batch included."""
        if size < 1:
            raise RolloutBufferError("minibatch size must be >= 1")
        observations, policy = self.tensor_batch(keys=keys, device=device)
        order = rng.permutation(len(self._transitions))
        for start in range(0, order.shape[0], size):
            index = np.sort(order[start : start + size])
            selector = torch.as_tensor(index)
            yield RolloutBatch(
                observations=select_observation_batch(observations, selector),
                actions=policy["action"][selector],
                old_log_probs=policy["old_log_prob"][selector],
                old_values=policy["old_value"][selector],
                advantages=policy["advantage"][selector],
                returns=policy["return"][selector],
                indices=index,
            )

    # ------------------------------------------------------------- sequences
    def hidden_out_for(self, rows: Sequence[int]) -> np.ndarray | None:
        """Stored ``hidden_out`` for ``rows`` as ``[layers, R, hidden]``, or ``None``."""
        return self._hidden_for(rows, self._hidden_out, "hidden_out")

    def hidden_in_for(self, rows: Sequence[int]) -> np.ndarray | None:
        """Stored ``hidden_in`` for ``rows`` as ``[layers, R, hidden]``, or ``None``."""
        return self._hidden_for(rows, self._hidden_in, "hidden_in")

    def _hidden_for(
        self,
        rows: Sequence[int],
        source: Sequence[np.ndarray | None],
        name: str,
    ) -> np.ndarray | None:
        indices = [int(index) for index in rows]
        if not indices:
            return None
        states = [source[index] for index in indices]
        missing = [index for index, state in zip(indices, states) if state is None]
        if missing:
            raise RolloutBufferError(
                f"rows {missing[:8]} have no stored {name}; recurrent sequence batching "
                "needs a state for every row (was the rollout collected non-recurrently?)"
            )
        return np.stack(states, axis=1)

    def sequence_minibatches(
        self,
        size: int,
        sequence_length: int,
        *,
        rng: np.random.Generator,
        device: torch.device | str = "cpu",
        keys: Sequence[str] | None = None,
    ) -> Iterator[SequenceBatch]:
        """One epoch's sequence minibatches: whole contiguous chunks of each episode.

        Rows are grouped by ``(env_id, episode_id)`` in production order and cut into
        chunks of at most ``sequence_length``.  A chunk also ends at a ``step_id``
        discontinuity: a dropped step leaves the accepted rows non-adjacent, and replaying
        across that gap would not reproduce the state the collecting policy actually used.
        Each chunk is initialized from its first row's stored ``hidden_in``.

        ``size`` is a transition budget, not a hard cap: chunks are packed greedily, so a
        single chunk longer than ``size`` (``sequence_length > size``) is still yielded.
        """
        if size < 1:
            raise RolloutBufferError("minibatch size must be >= 1")
        if sequence_length < 1:
            raise RolloutBufferError(
                f"sequence_length must be >= 1, got {sequence_length}"
            )
        if self._advantages is None:
            raise RolloutBufferError("compute_gae has not been called for this rollout")

        groups: dict[tuple[str, int], list[int]] = {}
        order: list[tuple[str, int]] = []
        for index, transition in enumerate(self._transitions):
            key = (str(transition.env_id), int(transition.episode_id))
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(index)

        chunks: list[list[int]] = []
        for key in order:
            current: list[int] = []
            previous_step: int | None = None
            for index in groups[key]:
                step = int(self._transitions[index].step_id)
                if previous_step is not None and step <= previous_step:
                    raise RolloutBufferError(
                        f"rows for environment {key[0]!r} episode {key[1]} are not in "
                        f"increasing step order ({previous_step} then {step})"
                    )
                if current and (
                    len(current) >= sequence_length or step != previous_step + 1
                ):
                    chunks.append(current)
                    current = []
                current.append(index)
                previous_step = step
            if current:
                chunks.append(current)

        chunk_order = rng.permutation(len(chunks))
        batches: list[list[list[int]]] = []
        current_batch: list[list[int]] = []
        total = 0
        for position in chunk_order:
            chunk = chunks[int(position)]
            if current_batch and total + len(chunk) > size:
                batches.append(current_batch)
                current_batch = []
                total = 0
            current_batch.append(chunk)
            total += len(chunk)
        if current_batch:
            batches.append(current_batch)

        observations, policy = self.tensor_batch(keys=keys, device="cpu")
        target = torch.device(device)
        for batch_chunks in batches:
            yield self._sequence_batch(batch_chunks, observations, policy, target)

    def _sequence_batch(
        self,
        chunk_rows: Sequence[Sequence[int]],
        observations: Mapping[str, torch.Tensor],
        policy: Mapping[str, torch.Tensor],
        device: torch.device,
    ) -> SequenceBatch:
        count = len(chunk_rows)
        lengths = np.asarray([len(chunk) for chunk in chunk_rows], dtype=np.int64)
        time = int(lengths.max())

        def padded(source: torch.Tensor, trailing: tuple[int, ...], dtype: torch.dtype):
            out = torch.zeros((count, time, *trailing), dtype=dtype)
            for position, chunk in enumerate(chunk_rows):
                out[position, : len(chunk)] = source[torch.as_tensor(list(chunk))]
            return out.to(device)

        padded_observations = {
            key: padded(value, tuple(value.shape[1:]), value.dtype)
            for key, value in observations.items()
        }
        actions = padded(
            policy["action"], (int(policy["action"].shape[1]),), torch.float32
        )
        old_log_probs = padded(policy["old_log_prob"], (), torch.float32)
        old_values = padded(policy["old_value"], (), torch.float32)
        advantages = padded(policy["advantage"], (), torch.float32)
        returns = padded(policy["return"], (), torch.float32)

        sequence_mask = torch.zeros((count, time), dtype=torch.float32)
        for position, length in enumerate(lengths):
            sequence_mask[position, : int(length)] = 1.0
        sequence_mask = sequence_mask.to(device)

        states = [self._hidden_in[chunk[0]] for chunk in chunk_rows]
        missing = [
            int(chunk[0])
            for chunk, state in zip(chunk_rows, states)
            if state is None
        ]
        if missing:
            raise RolloutBufferError(
                f"rows {missing[:8]} have no stored hidden_in; sequence batching needs a "
                "rollout collected by a recurrent policy"
            )
        hidden_in = torch.as_tensor(
            np.stack(states, axis=1), dtype=torch.float32, device=device
        )

        indices = np.full((count, time), -1, dtype=np.int64)
        for position, chunk in enumerate(chunk_rows):
            indices[position, : len(chunk)] = list(chunk)

        return SequenceBatch(
            observations=padded_observations,
            actions=actions,
            old_log_probs=old_log_probs,
            old_values=old_values,
            advantages=advantages,
            returns=returns,
            sequence_mask=sequence_mask,
            hidden_in=hidden_in,
            indices=indices,
            lengths=lengths,
        )

    # ------------------------------------------------------------------ reporting
    def summary(self) -> dict[str, object]:
        stats = self._gae_stats
        return {
            "policy_version": int(self.policy_version),
            "target_transitions": int(self.target_transitions),
            "accepted_transitions": self.accepted,
            "overshoot": self.overshoot,
            "samples_taken": self.samples_taken,
            "instances": self.counts_per_instance(),
            "gae": None if stats is None else stats.as_dict(),
        }

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _hidden_array(
        value: torch.Tensor | np.ndarray | None, *, name: str
    ) -> np.ndarray | None:
        """``[layers, 1, hidden]`` -> detached CPU float32 ``[layers, hidden]``."""
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            array = value.detach().to(device="cpu", dtype=torch.float32).numpy()
        elif isinstance(value, np.ndarray):
            array = np.asarray(value, dtype=np.float32)
        else:
            raise RolloutBufferError(
                f"{name} must be a torch.Tensor or numpy.ndarray, got "
                f"{type(value).__name__}"
            )
        array = np.ascontiguousarray(array)
        if array.ndim != 3 or array.shape[1] != 1:
            raise RolloutBufferError(
                f"{name} must have shape [layers, 1, hidden], got {array.shape}"
            )
        return np.ascontiguousarray(array.reshape(array.shape[0], array.shape[2]))

    @staticmethod
    def _identity(transition: Transition) -> StepIdentity:
        return (transition.env_id, int(transition.episode_id), int(transition.step_id))
