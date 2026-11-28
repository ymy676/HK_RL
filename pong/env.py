"""The Atari Pong environment and its wrappers.

Two observation modes are supported:

* ``pixels`` (the standard Atari benchmark): ALE -> AtariPreprocessing (no-op reset,
  4-frame action repeat with max-pooling, grayscale, 84x84 resize) -> reward clipping ->
  4-frame stack.  Observation shape ``(4, 84, 84)`` uint8.
* ``ram`` (the structured-state analogue): ALE with ``obs_type="ram"``, frameskip 4,
  no-op reset and reward clipping.  Observation shape ``(128,)`` uint8.  The RAM contains
  the ball and paddle positions directly, which is much closer to the structured
  observations the Hollow Knight model was designed for.

Pong's action set is six discrete actions (NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE,
LEFTFIRE).  The player controls the right paddle; actions 2 and 3 move it up and down.
An episode ends when one side reaches 21 points, and ALE itself caps an episode at 108,000
emulated frames (27,000 decisions at frameskip 4).
"""

from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
import numpy as np

try:  # ale-py registers the ALE namespace with Gymnasium when imported.
    import ale_py

    gym.register_envs(ale_py)
except ImportError as exc:  # pragma: no cover - depends on the optional install
    raise ImportError(
        "Atari Pong needs ale-py; install it with `pip install ale-py` "
        "(it bundles the ROMs for ALE/Pong-v5)"
    ) from exc

from gymnasium.wrappers import AtariPreprocessing, ClipReward, FrameStackObservation
from gymnasium.vector import SyncVectorEnv

ENV_ID = "ALE/Pong-v5"

#: Pong's six actions, in ALE order.
PONG_ACTIONS: tuple[str, ...] = ("NOOP", "FIRE", "RIGHT", "LEFT", "RIGHTFIRE", "LEFTFIRE")


class NoopReset(gym.Wrapper):
    """Take 1-``noop_max`` NOOP actions after every reset (standard Atari practice)."""

    def __init__(self, env: gym.Env, *, noop_max: int = 30, seed: int = 0) -> None:
        super().__init__(env)
        self.noop_max = int(noop_max)
        self._rng = np.random.default_rng(int(seed))

    def reset(self, **kwargs: Any):
        obs, info = self.env.reset(**kwargs)
        if self.noop_max > 0:
            for _ in range(int(self._rng.integers(1, self.noop_max + 1))):
                obs, _reward, terminated, truncated, info = self.env.step(0)
                if terminated or truncated:
                    obs, info = self.env.reset()
        return obs, info


def make_env(
    seed: int = 0,
    *,
    obs_mode: str = "pixels",
    env_id: str = ENV_ID,
    frame_skip: int = 4,
    screen_size: int = 84,
    stack: int = 4,
    sticky_actions: float = 0.0,
    clip_reward: bool = True,
    render_mode: str | None = None,
) -> Callable[[], gym.Env]:
    """Return a picklable thunk that builds one wrapped Pong environment."""
    if obs_mode not in ("pixels", "ram"):
        raise ValueError("obs_mode must be pixels or ram")
    if obs_mode == "ram":
        return make_ram_env(
            seed,
            env_id=env_id,
            frame_skip=frame_skip,
            sticky_actions=sticky_actions,
            clip_reward=clip_reward,
            render_mode=render_mode,
        )

    def thunk() -> gym.Env:
        env = gym.make(
            env_id,
            frameskip=1,
            repeat_action_probability=float(sticky_actions),
            full_action_space=False,
            max_episode_steps=None,
            render_mode=render_mode,
        )
        env = AtariPreprocessing(
            env,
            noop_max=30,
            frame_skip=int(frame_skip),
            screen_size=int(screen_size),
            terminal_on_life_loss=False,
            grayscale_obs=True,
            scale_obs=False,
        )
        if clip_reward:
            env = ClipReward(env, min_reward=-1.0, max_reward=1.0)
        env = FrameStackObservation(env, stack_size=int(stack))
        env.reset(seed=int(seed))
        env.action_space.seed(int(seed))
        return env

    return thunk


def make_ram_env(
    seed: int = 0,
    *,
    env_id: str = ENV_ID,
    frame_skip: int = 4,
    sticky_actions: float = 0.0,
    clip_reward: bool = True,
    render_mode: str | None = None,
    noop_max: int = 30,
) -> Callable[[], gym.Env]:
    """Return a thunk for the structured 128-byte RAM observation mode."""

    def thunk() -> gym.Env:
        env = gym.make(
            env_id,
            obs_type="ram",
            frameskip=int(frame_skip),
            repeat_action_probability=float(sticky_actions),
            full_action_space=False,
            max_episode_steps=None,
            render_mode=render_mode,
        )
        env = NoopReset(env, noop_max=noop_max, seed=seed)
        if clip_reward:
            env = ClipReward(env, min_reward=-1.0, max_reward=1.0)
        env.reset(seed=int(seed))
        env.action_space.seed(int(seed))
        return env

    return thunk


def make_vec_env(
    n_envs: int,
    seed: int = 0,
    *,
    obs_mode: str = "pixels",
    env_id: str = ENV_ID,
    frame_skip: int = 4,
    screen_size: int = 84,
    stack: int = 4,
    sticky_actions: float = 0.0,
    clip_reward: bool = True,
) -> SyncVectorEnv:
    """A synchronous vector environment of ``n_envs`` wrapped Pong instances.

    ``SyncVectorEnv`` is deliberate: ALE's emulator core is C++ and fast enough that
    sequential Pong environments sustain well over 2,000 decisions/s, and it avoids the
    spawn/pickling overhead of ``AsyncVectorEnv`` on Windows.
    """
    thunks = [
        make_env(
            seed + index,
            obs_mode=obs_mode,
            env_id=env_id,
            frame_skip=frame_skip,
            screen_size=screen_size,
            stack=stack,
            sticky_actions=sticky_actions,
            clip_reward=clip_reward,
        )
        for index in range(int(n_envs))
    ]
    return SyncVectorEnv(thunks)


def env_summary(env: gym.Env) -> dict[str, Any]:
    return {
        "observation_space": str(env.observation_space),
        "action_space": str(env.action_space),
        "action_meanings": list(PONG_ACTIONS),
    }
