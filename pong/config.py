"""Configuration for the Pong benchmark.

One frozen dataclass holds every knob: environment wrappers, architecture switches, PPO
hyper-parameters and logging.  The training script builds it from CLI flags and writes it
into the run directory, so a run is reproducible from its own artifacts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PongConfig:
    """Everything one Pong run needs.

    A ``step`` is one policy decision: the ALE frameskip is 4, so ``total_steps=400_000``
    means 1.6M emulator frames.  ``n_envs * rollout_len`` transitions are collected per PPO
    update; with the defaults that is 2,000 steps per update and exactly 200 updates.
    """

    # -- environment -------------------------------------------------------------
    env_id: str = "ALE/Pong-v5"
    #: "pixels" (84x84 frame stack) or "ram" (structured 128-byte state).
    obs_mode: str = "pixels"
    n_envs: int = 16
    rollout_len: int = 125
    total_steps: int = 400_000
    frame_skip: int = 4
    screen_size: int = 84
    stack: int = 4
    sticky_actions: float = 0.0
    clip_reward: bool = True

    # -- architecture ------------------------------------------------------------
    #: Keep the HK model's shared GRU.  ``False`` gives the frame-local ablation.
    use_gru: bool = True
    dropout: float = 0.1
    feature_dim: int = 512
    #: Gain of the actor head final layer.  The HK model uses PyTorch default init
    #: (gain ~1); the usual PPO 0.01 gain makes a six-way policy state-blind for far too
    #: long at a 400k-step budget.
    actor_gain: float = 1.0
    #: Observation normalisation for the pixel front-end: "none" (divide by 255 only),
    #: "frame" (standardise each stacked observation by its own mean/std) or "global"
    #: (Pong-wide constants).  Pong backgrounds dominate a raw frame; standardising
    #: raises the state-dependent feature variation roughly 4-5x.
    obs_norm: str = "frame"

    # -- PPO ---------------------------------------------------------------------
    epochs: int = 4
    minibatch_envs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.1
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    adam_eps: float = 1.0e-5
    normalize_advantage: bool = True
    target_kl: float | None = None

    # -- evaluation --------------------------------------------------------------
    eval_interval: int = 10_000
    eval_episodes: int = 4
    eval_max_steps: int = 30_000
    eval_deterministic: bool = True

    # -- run ---------------------------------------------------------------------
    seed: int = 1
    device: str = "cuda"
    run_dir: str = "runs/pong"
    run_name: str | None = None
    save_interval: int = 50_000
    log_every: int = 1

    def __post_init__(self) -> None:
        if self.n_envs < 1:
            raise ValueError("n_envs must be >= 1")
        if self.rollout_len < 2:
            raise ValueError("rollout_len must be >= 2")
        if self.total_steps < 1:
            raise ValueError("total_steps must be >= 1")
        if self.frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")
        if self.stack < 1:
            raise ValueError("stack must be >= 1")
        if self.obs_mode not in ("pixels", "ram"):
            raise ValueError("obs_mode must be pixels or ram")
        if self.obs_mode == "ram" and self.stack != 1:
            raise ValueError("RAM observations are already Markov; stack must be 1")
        if not (0.0 <= self.sticky_actions <= 1.0):
            raise ValueError("sticky_actions must be in [0, 1]")
        if self.minibatch_envs < 1 or self.minibatch_envs > self.n_envs:
            raise ValueError("minibatch_envs must be in [1, n_envs]")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError("gamma must be in [0, 1]")
        if not (0.0 <= self.gae_lambda <= 1.0):
            raise ValueError("gae_lambda must be in [0, 1]")
        if self.clip_coef <= 0:
            raise ValueError("clip_coef must be > 0")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if self.eval_episodes < 1:
            raise ValueError("eval_episodes must be >= 1")

    # -- derived -----------------------------------------------------------------
    @property
    def batch_steps(self) -> int:
        """Environment decisions collected per PPO update."""
        return int(self.n_envs) * int(self.rollout_len)

    @property
    def planned_updates(self) -> int:
        """Updates needed to reach ``total_steps`` (the last one may overshoot slightly)."""
        return max(1, -(-int(self.total_steps) // self.batch_steps))

    @property
    def frames_per_step(self) -> int:
        return int(self.frame_skip)

    @property
    def total_frames(self) -> int:
        return int(self.total_steps) * int(self.frame_skip)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
