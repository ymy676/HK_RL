"""PPO training for the Hollow Knight structured-state RL environment.

This package is the algorithm the rest of the project deliberately left out.  It consumes the
existing pieces and adds nothing to them:

* :class:`~hk_rl_env.envs.hk_env.HollowKnightEnv` -- the environment, unchanged;
* :class:`~hk_rl_env.rl.transition.Transition` -- the unit of experience, unchanged (it gains
  no field; the policy quantities a rollout needs live on the rollout);
* :class:`~hk_rl_env.rl.sampler.TransitionCollector` -- per-instance episode/step stamping and
  the genuine-terminal auto-reset;
* :class:`~model.actor_critic.HollowKnightActorCritic` -- the network, including its optional
  shared GRU; its nine raw logits become one independent Bernoulli per slot, exactly as the
  model documents.  The recurrent state is threaded through the rollout, never stored on the
  policy;
* :class:`~hk_rl_env.rl.metrics.MetricsWriter`, :class:`~hk_rl_env.rl.losses.LossOutput`,
  :func:`~hk_rl_env.rl.checkpoint.save_checkpoint` -- the logging, loss-reporting and
  checkpoint boundaries.

It lives outside ``hk_rl_env/`` on purpose: that package is framework-free (nothing under it
imports torch), and the algorithm needs PyTorch.

Quick start (offline, mock instances)::

    from training import PPOTrainer, load_training_config

    instances, config = load_training_config("configs/train_mock.yaml")
    with PPOTrainer.build(instances, config) as trainer:
        reports = trainer.train(rollouts=3)
    print(reports[-1].metrics["sampling/accepted_transitions"])

See ``docs/training.md``.
"""

from __future__ import annotations

from .batching import BatcherClosed, BatcherError, BatcherTimeout, BatchingStats, BatchedPolicyServer
from .checkpoint import (
    TRAINING_CHECKPOINT_FORMAT_VERSION,
    LoadedTrainingCheckpoint,
    TrainingCheckpointError,
    load_training_checkpoint,
    save_training_checkpoint,
    training_checkpoint_manager,
)
from .collector import (
    EpisodeRecord,
    InstanceMeasures,
    RolloutCollectionError,
    RolloutCollector,
    RolloutMeasures,
    UnfinishedEpisode,
)
from .config import (
    DEBUG_ROLE,
    EVAL_ROLE,
    TRAIN_ROLE,
    EvalConfig,
    PPOConfig,
    SamplingConfig,
    TrainingConfig,
    TrainingConfigError,
    load_boss_training_config,
    load_training_config,
)
from .evaluate import EvalResult, EvalRunner
from .freeze import ProcessFreezer, build_process_freezer
from .monitoring import (
    CompositeMetricsWriter,
    SummaryWriterAdapter,
    build_metrics_writer,
    build_tensorboard_writer,
)
from .policy import ActorCriticOutput, BernoulliPolicy, PolicyStep, actions_to_array
from .ppo import PPOError, PPOLossTerms, PPOUpdater, UpdateStats, compute_loss, explained_variance
from .rollout import (
    DuplicateTransitionError,
    GAEStats,
    RolloutBatch,
    RolloutBuffer,
    RolloutBufferError,
    SequenceBatch,
    compute_gae,
    episode_groups,
)
from .tensors import (
    observation_to_tensors,
    single_observation_tensors,
    stacked_observation_tensors,
    to_device,
)
from .trainer import PPOTrainer, RolloutReport, configure_torch_threads, resolve_device

__all__ = [
    # configuration
    "TrainingConfig",
    "TrainingConfigError",
    "PPOConfig",
    "SamplingConfig",
    "EvalConfig",
    "load_training_config",
    "load_boss_training_config",
    "TRAIN_ROLE",
    "EVAL_ROLE",
    "DEBUG_ROLE",
    # the loop
    "PPOTrainer",
    "RolloutReport",
    "resolve_device",
    "configure_torch_threads",
    # collection
    "RolloutCollector",
    "RolloutMeasures",
    "InstanceMeasures",
    "EpisodeRecord",
    "UnfinishedEpisode",
    "RolloutCollectionError",
    # rollout and GAE
    "RolloutBuffer",
    "RolloutBatch",
    "SequenceBatch",
    "RolloutBufferError",
    "DuplicateTransitionError",
    "GAEStats",
    "compute_gae",
    "episode_groups",
    # policy
    "BernoulliPolicy",
    "PolicyStep",
    "ActorCriticOutput",
    "actions_to_array",
    # batched inference
    "BatchedPolicyServer",
    "BatchingStats",
    "BatcherError",
    "BatcherClosed",
    "BatcherTimeout",
    # update
    "PPOUpdater",
    "PPOError",
    "PPOLossTerms",
    "UpdateStats",
    "compute_loss",
    "explained_variance",
    # evaluation
    "EvalRunner",
    "EvalResult",
    # tensors
    "observation_to_tensors",
    "single_observation_tensors",
    "stacked_observation_tensors",
    "to_device",
    # freeze
    "ProcessFreezer",
    "build_process_freezer",
    # monitoring
    "build_metrics_writer",
    "build_tensorboard_writer",
    "CompositeMetricsWriter",
    "SummaryWriterAdapter",
    # checkpoints
    "save_training_checkpoint",
    "load_training_checkpoint",
    "training_checkpoint_manager",
    "LoadedTrainingCheckpoint",
    "TrainingCheckpointError",
    "TRAINING_CHECKPOINT_FORMAT_VERSION",
]
