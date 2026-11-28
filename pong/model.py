"""The Pong actor-critic: the HK model core with a pixel front-end.

The Hollow Knight actor-critic consumes a structured observation contract (player, boss,
threats, terrain) and emits nine independent Bernoulli logits.  Pong has neither of those,
so this benchmark swaps exactly two pieces and keeps the rest of the architecture intact:

    frame stack (4, 84, 84)
      -> CNN + linear        (replacement for the structured encoders) -> 512
      -> FusionMLP(512 -> 256 -> 512, dropout)      (same module and widths as model/)
      -> shared nn.GRU(512 -> 512)                  (same width and depth as model/)
      -> actor  MLP 512 -> 128 -> 6                 (same head widths, categorical)
      -> critic MLP 512 -> 128 -> 1

The recurrent state is caller-owned, as in model/actor_critic.py: the model never stores
it, so collection and PPO updates can each carry their own state.

Sequence forward
----------------
PPO updates a rollout chunk as a sequence [B, T, ...].  Pong episodes end mid-chunk, and
an advantage must never flow across a reset, so forward_sequence accepts a resets mask and
zeroes the carried hidden state before the step that starts a new episode.  When no reset
occurs in the chunk it takes a single nn.GRU call; otherwise it walks the chunk one step at
a time.  Both paths compute the same thing.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from model.config import (
    ACTOR_HIDDEN_DIM,
    CRITIC_HIDDEN_DIM,
    FUSION_HIDDEN_DIM,
    FUSION_OUTPUT_DIM,
    GRU_HIDDEN_DIM,
    GRU_LAYERS,
)
from model.fusion import FusionMLP

__all__ = ["PongActorCritic", "PONG_OBS_MEAN", "PONG_OBS_STD"]

#: Pong-wide grayscale statistics (0-1 scale), measured from ALE/Pong-v5 frames.
PONG_OBS_MEAN = 0.4168724
PONG_OBS_STD = 0.1852770


def _orthogonal_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> None:
    for layer in module.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.orthogonal_(layer.weight, gain=gain)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


class PongActorCritic(nn.Module):
    """CNN front-end plus the HK model Fusion/GRU/heads, for Pong."""

    def __init__(
        self,
        num_actions: int = 6,
        *,
        in_channels: int = 4,
        screen_size: int = 84,
        use_gru: bool = True,
        dropout: float = 0.1,
        feature_dim: int = 512,
        actor_gain: float = 1.0,
        obs_norm: str = "frame",
        obs_mode: str = "pixels",
        ram_dim: int = 128,
    ) -> None:
        super().__init__()
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1")
        if in_channels < 1 or screen_size < 8:
            raise ValueError("in_channels must be >= 1 and screen_size >= 8")
        self.num_actions = int(num_actions)
        self.in_channels = int(in_channels)
        self.screen_size = int(screen_size)
        self.use_gru = bool(use_gru)
        self.feature_dim = int(feature_dim)
        self.actor_gain = float(actor_gain)
        if obs_norm not in ("none", "frame", "global"):
            raise ValueError("obs_norm must be none, frame or global")
        self.obs_norm = str(obs_norm)
        if obs_mode not in ("pixels", "ram"):
            raise ValueError("obs_mode must be pixels or ram")
        self.obs_mode = str(obs_mode)
        self.ram_dim = int(ram_dim)

        if self.obs_mode == "ram":
            self.cnn = None
            self.feature = None
            self.ram_encoder = nn.Sequential(
                nn.Linear(self.ram_dim, self.feature_dim), nn.ReLU()
            )
        else:
            self.ram_encoder = None
            self.cnn = nn.Sequential(
                nn.Conv2d(self.in_channels, 32, kernel_size=8, stride=4),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1),
                nn.ReLU(),
                nn.Flatten(),
            )
            with torch.no_grad():
                dummy = torch.zeros(1, self.in_channels, self.screen_size, self.screen_size)
                cnn_out = int(self.cnn(dummy).shape[1])
            self.feature = nn.Sequential(nn.Linear(cnn_out, self.feature_dim), nn.ReLU())

        self.fusion = FusionMLP(
            input_dim=self.feature_dim,
            hidden_dim=FUSION_HIDDEN_DIM,
            output_dim=FUSION_OUTPUT_DIM,
            dropout=float(dropout),
        )

        if self.use_gru:
            self.gru = nn.GRU(
                input_size=FUSION_OUTPUT_DIM,
                hidden_size=GRU_HIDDEN_DIM,
                num_layers=GRU_LAYERS,
                batch_first=True,
                dropout=0.0,
            )
            head_dim = GRU_HIDDEN_DIM
        else:
            self.gru = None
            head_dim = FUSION_OUTPUT_DIM

        self.actor = nn.Sequential(
            nn.Linear(head_dim, ACTOR_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(ACTOR_HIDDEN_DIM, self.num_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(head_dim, CRITIC_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(CRITIC_HIDDEN_DIM, 1),
        )

        self._init_parameters()

    def _init_parameters(self) -> None:
        if self.obs_mode == "pixels":
            _orthogonal_init(self.cnn, gain=math.sqrt(2.0))
            _orthogonal_init(self.feature, gain=math.sqrt(2.0))
        else:
            _orthogonal_init(self.ram_encoder, gain=math.sqrt(2.0))
        _orthogonal_init(self.fusion, gain=math.sqrt(2.0))
        _orthogonal_init(self.actor, gain=math.sqrt(2.0))
        _orthogonal_init(self.critic, gain=math.sqrt(2.0))
        nn.init.orthogonal_(self.actor[-1].weight, gain=self.actor_gain)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)
        if self.gru is not None:
            for name, param in self.gru.named_parameters():
                if "weight_ih" in name or "weight_hh" in name:
                    nn.init.orthogonal_(param)
                elif "bias" in name:
                    nn.init.zeros_(param)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        shape = frames.shape
        if self.obs_mode == "ram":
            if tuple(shape[-1:]) != (self.ram_dim,):
                raise ValueError(
                    f"RAM frames must end in ({self.ram_dim},), got {tuple(shape)}"
                )
            flat = frames.reshape(-1, self.ram_dim)
            x = self.ram_encoder(flat.float().div_(255.0))
            return x.reshape(*shape[:-1], self.feature_dim)
        expected = (self.in_channels, self.screen_size, self.screen_size)
        if tuple(shape[-3:]) != expected:
            raise ValueError(f"frames must end in {expected}, got {tuple(shape)}")
        flat = frames.reshape(-1, *expected)
        x = flat.float().div_(255.0)
        if self.obs_norm == "frame":
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True).clamp_min(1.0e-5)
            x = (x - mean) / std
        elif self.obs_norm == "global":
            x = (x - PONG_OBS_MEAN) / PONG_OBS_STD
        x = self.cnn(x)
        x = self.feature(x)
        return x.reshape(*shape[:-3], self.feature_dim)

    def initial_hidden(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor | None:
        if not self.use_gru:
            return None
        if device is None:
            device = next(self.parameters()).device
        return torch.zeros(
            GRU_LAYERS, int(batch_size), GRU_HIDDEN_DIM, dtype=dtype, device=device
        )

    def _prepare_hidden(self, hidden, batch_size, device, dtype):
        if hidden is None:
            return torch.zeros(
                GRU_LAYERS, batch_size, GRU_HIDDEN_DIM, dtype=dtype, device=device
            )
        if tuple(hidden.shape) != (GRU_LAYERS, batch_size, GRU_HIDDEN_DIM):
            raise ValueError(
                f"hidden must have shape {(GRU_LAYERS, batch_size, GRU_HIDDEN_DIM)}, "
                f"got {tuple(hidden.shape)}"
            )
        return hidden.to(device=device, dtype=dtype)

    def forward(self, frames: torch.Tensor, hidden: torch.Tensor | None = None):
        expected_rank = 2 if self.obs_mode == "ram" else 4
        if frames.ndim != expected_rank:
            raise ValueError(
                f"one-frame forward needs rank {expected_rank} for {self.obs_mode} "
                f"observations, got {tuple(frames.shape)}"
            )
        features = self.encode(frames)
        fused = self.fusion(features)
        if self.gru is not None:
            h_in = self._prepare_hidden(hidden, fused.shape[0], fused.device, fused.dtype)
            out, h_out = self.gru(fused.unsqueeze(1), h_in)
            head = out[:, 0]
        else:
            if hidden is not None:
                raise ValueError("hidden was provided but this model has no GRU")
            head = fused
            h_out = None
        return self.actor(head), self.critic(head), h_out

    def forward_sequence(self, frames: torch.Tensor, hidden=None, resets=None):
        expected_rank = 3 if self.obs_mode == "ram" else 5
        if frames.ndim != expected_rank:
            raise ValueError(
                f"sequence forward needs rank {expected_rank} for {self.obs_mode} "
                f"observations, got {tuple(frames.shape)}"
            )
        batch, time = int(frames.shape[0]), int(frames.shape[1])
        features = self.encode(frames)
        fused = self.fusion(features)

        if self.gru is not None:
            h = self._prepare_hidden(hidden, batch, fused.device, fused.dtype)
            if resets is not None:
                if tuple(resets.shape) != (batch, time):
                    raise ValueError(
                        f"resets must have shape {(batch, time)}, got {tuple(resets.shape)}"
                    )
                resets = resets.to(device=fused.device, dtype=torch.bool)
                h = h * (~resets[:, 0]).view(1, batch, 1).to(h.dtype)
                if bool(resets[:, 1:].any()):
                    outputs = []
                    for t in range(time):
                        if t > 0:
                            h = h * (~resets[:, t]).view(1, batch, 1).to(h.dtype)
                        step, h = self.gru(fused[:, t : t + 1], h)
                        outputs.append(step[:, 0])
                    head = torch.stack(outputs, dim=1)
                else:
                    head, h = self.gru(fused, h)
            else:
                head, h = self.gru(fused, h)
            hidden_out = h
        else:
            if hidden is not None:
                raise ValueError("hidden was provided but this model has no GRU")
            head = fused
            hidden_out = None

        return self.actor(head), self.critic(head), hidden_out

    @property
    def is_recurrent(self) -> bool:
        return self.gru is not None

    def architecture_summary(self) -> dict[str, Any]:
        return {
            "obs_mode": self.obs_mode,
            "frontend": "mlp-ram" if self.obs_mode == "ram" else "cnn",
            "in_channels": self.in_channels,
            "screen_size": self.screen_size,
            "feature_dim": self.feature_dim,
            "fusion_hidden_dim": FUSION_HIDDEN_DIM,
            "fusion_output_dim": FUSION_OUTPUT_DIM,
            "use_gru": self.use_gru,
            "gru_hidden_dim": GRU_HIDDEN_DIM if self.use_gru else None,
            "gru_layers": GRU_LAYERS if self.use_gru else None,
            "actor_hidden_dim": ACTOR_HIDDEN_DIM,
            "critic_hidden_dim": CRITIC_HIDDEN_DIM,
            "num_actions": self.num_actions,
            "actor_gain": self.actor_gain,
            "obs_norm": self.obs_norm,
            "parameter_count": sum(p.numel() for p in self.parameters()),
        }
