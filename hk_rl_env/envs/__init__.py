"""Environment assembly: the Gymnasium environment, reward and episode lifecycle."""

from __future__ import annotations

from .episode import EpisodeSignals, EpisodeTracker
from .hk_env import (
    ClosedEnvironmentError,
    HollowKnightEnv,
    LiveIntegrationUnavailable,
    ResetFailed,
    StateTimeoutError,
    build_action_client,
    build_state_source,
)
from .reward import RewardBreakdown, RewardCalculator, RewardManager

__all__ = [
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
]
