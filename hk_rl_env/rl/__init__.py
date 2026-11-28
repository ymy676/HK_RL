"""RL infrastructure layer.

The pieces a training loop needs *around* an algorithm -- and nothing that is an algorithm.
This package contains no network, no policy, no value function, no loss formula and no
optimiser; it is the plumbing that lets such things be dropped in later without rewriting
the data structures underneath them.

* :mod:`~hk_rl_env.rl.transition` -- :class:`Transition`, the unit of experience, and
  :class:`Batch`, a stacked sample.
* :mod:`~hk_rl_env.rl.replay` -- :class:`ReplayBuffer`, a fixed-capacity FIFO store with
  random sampling, sequence sampling that respects episode boundaries, and save/restore.
* :mod:`~hk_rl_env.rl.sampler` -- :class:`TransitionCollector` and multi-environment
  collection, tagging every transition with its environment and episode.
* :mod:`~hk_rl_env.rl.losses` -- the :class:`LossModule` interface and :class:`LossOutput`.
* :mod:`~hk_rl_env.rl.metrics` -- a dependency-free metrics-logging boundary.
* :mod:`~hk_rl_env.rl.checkpoint` -- :class:`CheckpointManager` and atomic save/restore.
* :mod:`~hk_rl_env.rl.schedule` -- :class:`UpdateScheduler`, the collect/train cadence.

The reward manager lives with the environment (:class:`hk_rl_env.envs.reward.RewardManager`,
which is :class:`~hk_rl_env.envs.reward.RewardCalculator`): it is reused, not reimplemented
here, because reward is a property of the environment, not of the learner.
"""

from __future__ import annotations

from ..envs.reward import RewardBreakdown, RewardCalculator, RewardManager
from .checkpoint import (
    Checkpoint,
    CheckpointError,
    CheckpointManager,
    load_checkpoint,
    save_checkpoint,
)
from .losses import FunctionLoss, LossModule, LossOutput, WeightedSumLoss, combine_terms
from .metrics import (
    InMemoryMetricsLogger,
    JsonlMetricsLogger,
    MetricsRecord,
    MetricsWriter,
    flatten_mapping,
    mean_breakdowns,
)
from .replay import ReplayBuffer, ReplayBufferError
from .sampler import (
    RolloutStats,
    TransitionCollector,
    collect_parallel,
    collect_transitions,
    round_robin_action,
)
from .schedule import UpdateSchedule, UpdateScheduler
from .transition import Batch, Transition, stack_observations

__all__ = [
    # experience
    "Transition",
    "Batch",
    "stack_observations",
    # replay
    "ReplayBuffer",
    "ReplayBufferError",
    # reward manager (re-exported, not reimplemented)
    "RewardManager",
    "RewardCalculator",
    "RewardBreakdown",
    # collection
    "TransitionCollector",
    "RolloutStats",
    "collect_transitions",
    "collect_parallel",
    "round_robin_action",
    # loss interface
    "LossModule",
    "LossOutput",
    "combine_terms",
    "WeightedSumLoss",
    "FunctionLoss",
    # metrics
    "MetricsWriter",
    "MetricsRecord",
    "InMemoryMetricsLogger",
    "JsonlMetricsLogger",
    "flatten_mapping",
    "mean_breakdowns",
    # checkpoint
    "Checkpoint",
    "CheckpointError",
    "CheckpointManager",
    "save_checkpoint",
    "load_checkpoint",
    # schedule
    "UpdateSchedule",
    "UpdateScheduler",
]
