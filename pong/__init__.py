"""Atari Pong benchmark for the Hollow Knight actor-critic architecture.

This package is deliberately separate from ``model/`` and ``training/``: the HK model and
trainer consume structured Hollow Knight state over sockets, while Pong is a pixel task with
a six-way discrete action space.  What is shared is the architecture's core -- the Fusion MLP
(widths 256 -> 512), the shared 512-unit GRU and the 128-wide actor/critic heads -- plus the
PPO objective.  Only the observation front-end (a CNN instead of the structured encoders)
and the policy head (a categorical distribution instead of nine independent Bernoulli slots)
differ.
"""

from .config import PongConfig
from .env import ENV_ID, make_env, make_vec_env
from .model import PongActorCritic

__all__ = ["PongConfig", "PongActorCritic", "ENV_ID", "make_env", "make_vec_env"]
