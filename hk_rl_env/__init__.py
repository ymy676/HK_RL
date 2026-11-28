"""Structured-state reinforcement-learning environment infrastructure for Hollow Knight.

This package consumes the structured JSONL game state produced by the ``HKRLEnvV2``
Hollow Knight mod (one JSON object per sample, 40 Hz target) and exposes a Gymnasium
environment over a fixed-shape numeric observation contract.

Scope note
----------
This package deliberately contains **no neural-network code and no RL algorithm**.  It
provides the environment boundary only: state reading, validation, observation
construction, action communication, rewards, episode lifecycle and diagnostics.  Model
design and policy optimisation belong to a later phase.

Nothing in this package launches Hollow Knight.  Input leaves it through one explicit
boundary: the action protocol, carried by a socket to the game-side receiver in the
separate HKRLReceiver repository.  That receiver has been run live (movement, jump and
attack), and protocol v6 gives it a ``reset`` command that ends the boss fight in progress
and starts a named one, so an episode boundary can be a real fight rather than wherever the
game happened to be.

Quick start (offline, no game)::

    from hk_rl_env import EnvConfig, Mode, HollowKnightEnv

    env = HollowKnightEnv(EnvConfig(instance_id="mock_0", mode=Mode.MOCK, seed=1))
    obs, info = env.reset(seed=1)
    obs, reward, terminated, truncated, info = env.step(10)
    env.close()
"""

from __future__ import annotations

__version__ = "0.1.0"

from .action.client import ActionClientError, ActionClientStats, CommandHandle, GameActionClient
from .action.protocol import (
    PROTOCOL_VERSION,
    RESET_FIGHT_LIVE,
    RESET_PHASES,
    AckStatus,
    ActionAck,
    ActionCommand,
    CancelCommand,
    CommandStage,
    MessageKind,
    ProtocolError,
    ReleaseCommand,
    ResetCommand,
    decode_message,
    encode_message,
)
from .action.spec import (
    ACTION_BUTTONS,
    ACTION_DIM,
    InvalidActionError,
    ResolvedAction,
    action_mask,
    button_names,
    resolve_action,
)
from .action.transports import (
    MockTransport,
    NamedPipeTransport,
    NullTransport,
    SocketTransport,
    Transport,
    TransportError,
    build_transport,
)
from .config import (
    BOSS_CONFIG_NAME,
    BOSS_CONFIG_ROOT,
    BOSS_REWARD_NAME,
    BOSS_VOCABULARY_NAME,
    RESET_FIRST_RUN,
    RESET_ON_FAILURE,
    ActionConfig,
    ConfigError,
    EnvConfig,
    EpisodeConfig,
    InstanceConfig,
    Mode,
    ObservationConfig,
    OnStateTimeout,
    OutOfOrderPolicy,
    ReaderConfig,
    ResetConfig,
    RewardConfig,
    available_bosses,
    boss_directory,
    load_boss_document,
    load_boss_instances,
    load_configs,
    load_instances,
)
from .diagnostics import RateLimitedLogger, configure_logging, get_logger
from .envs.hk_env import (
    ClosedEnvironmentError,
    HollowKnightEnv,
    LiveIntegrationUnavailable,
    ResetFailed,
    StateTimeoutError,
    build_action_client,
    build_state_source,
)
from .envs.episode import EpisodeSignals, EpisodeTracker
from .envs.reward import RewardBreakdown, RewardCalculator, RewardManager
from .instances import InstanceWorker, MultiInstanceManager, WorkerSnapshot, build_env
from .observation.builder import ObservationBuilder
from .observation.spec import ObservationSpec, make_spec
from .rl import (
    Batch,
    Checkpoint,
    CheckpointManager,
    InMemoryMetricsLogger,
    JsonlMetricsLogger,
    LossModule,
    LossOutput,
    ReplayBuffer,
    Transition,
    TransitionCollector,
    UpdateSchedule,
    UpdateScheduler,
    collect_parallel,
    collect_transitions,
    load_checkpoint,
    save_checkpoint,
)
from .state.reader import JsonlStateReader, ReaderStats
from .state.schema import CanonicalState, ReaderHealth, StateEnvelope
from .state.sources import (
    JsonlFileStateSource,
    MockOptions,
    MockStateSource,
    ReplayStateSource,
    StateSource,
    StateSourceError,
)

__all__ = [
    "__version__",
    # configuration
    "EnvConfig",
    "InstanceConfig",
    "ReaderConfig",
    "ObservationConfig",
    "ActionConfig",
    "RewardConfig",
    "EpisodeConfig",
    "ResetConfig",
    "Mode",
    "OnStateTimeout",
    "OutOfOrderPolicy",
    "ConfigError",
    "RESET_FIRST_RUN",
    "RESET_ON_FAILURE",
    "load_configs",
    "load_instances",
    # per-boss configuration folders
    "BOSS_CONFIG_ROOT",
    "BOSS_CONFIG_NAME",
    "BOSS_VOCABULARY_NAME",
    "BOSS_REWARD_NAME",
    "boss_directory",
    "available_bosses",
    "load_boss_document",
    "load_boss_instances",
    # state pipeline
    "JsonlStateReader",
    "ReaderStats",
    "CanonicalState",
    "StateEnvelope",
    "ReaderHealth",
    "StateSource",
    "StateSourceError",
    "JsonlFileStateSource",
    "ReplayStateSource",
    "MockStateSource",
    "MockOptions",
    # observation contract
    "ObservationBuilder",
    "ObservationSpec",
    "make_spec",
    # action layer
    "ACTION_BUTTONS",
    "ACTION_DIM",
    "InvalidActionError",
    "ResolvedAction",
    "button_names",
    "resolve_action",
    "action_mask",
    "PROTOCOL_VERSION",
    "MessageKind",
    "AckStatus",
    "CommandStage",
    "ProtocolError",
    "ActionCommand",
    "CancelCommand",
    "ReleaseCommand",
    "ResetCommand",
    "ActionAck",
    "RESET_PHASES",
    "RESET_FIGHT_LIVE",
    "encode_message",
    "decode_message",
    "GameActionClient",
    "CommandHandle",
    "ActionClientStats",
    "ActionClientError",
    "Transport",
    "TransportError",
    "MockTransport",
    "NullTransport",
    "SocketTransport",
    "NamedPipeTransport",
    "build_transport",
    # environment
    "HollowKnightEnv",
    "LiveIntegrationUnavailable",
    "ClosedEnvironmentError",
    "StateTimeoutError",
    "ResetFailed",
    "build_state_source",
    "build_action_client",
    "RewardCalculator",
    "RewardManager",
    "RewardBreakdown",
    "EpisodeTracker",
    "EpisodeSignals",
    # multi-instance
    "InstanceWorker",
    "MultiInstanceManager",
    "WorkerSnapshot",
    "build_env",
    # RL infrastructure
    "Transition",
    "Batch",
    "ReplayBuffer",
    "TransitionCollector",
    "collect_transitions",
    "collect_parallel",
    "LossModule",
    "LossOutput",
    "UpdateSchedule",
    "UpdateScheduler",
    "Checkpoint",
    "CheckpointManager",
    "save_checkpoint",
    "load_checkpoint",
    "InMemoryMetricsLogger",
    "JsonlMetricsLogger",
    # diagnostics
    "configure_logging",
    "get_logger",
    "RateLimitedLogger",
]
