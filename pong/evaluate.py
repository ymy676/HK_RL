"""Deterministic/stochastic evaluation for the Pong benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch.distributions import Categorical

from .model import PongActorCritic

__all__ = ["EpisodeResult", "evaluate", "save_gif"]


@dataclass
class EpisodeResult:
    """One evaluated game."""

    return_: float
    length: int
    scored: int
    allowed: int
    perfect: bool
    actions: list[int] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "return": float(self.return_),
            "length": int(self.length),
            "scored": int(self.scored),
            "allowed": int(self.allowed),
            "perfect": bool(self.perfect),
            "action_counts": {
                str(i): int(self.actions.count(i)) for i in sorted(set(self.actions))
            },
        }


def evaluate(
    model: PongActorCritic,
    env: Any,
    *,
    episodes: int = 4,
    device: torch.device | str = "cpu",
    deterministic: bool = True,
    max_steps: int = 20_000,
    record: bool = False,
) -> list[EpisodeResult]:
    """Run ``episodes`` games and return their scores.

    The environment must be a single (non-vector) wrapped env.  ``max_steps`` is a safety
    cap counted in policy decisions, not emulator frames; Pong's own goal of 21 points is
    the normal terminal condition and is what defines a perfect game.
    """
    device = torch.device(device)
    model.eval()
    results: list[EpisodeResult] = []

    for _episode in range(int(episodes)):
        obs, _info = env.reset()
        hidden = model.initial_hidden(1, device=device)
        total_return = 0.0
        length = 0
        scored = 0
        allowed = 0
        actions: list[int] = []
        frames: list[np.ndarray] = []
        done = False

        with torch.no_grad():
            while not done and length < int(max_steps):
                frame_t = torch.as_tensor(obs, dtype=torch.uint8, device=device).unsqueeze(0)
                logits, _value, hidden_next = model(frame_t, hidden)
                if deterministic:
                    action_t = torch.argmax(logits, dim=-1)
                else:
                    action_t = Categorical(logits=logits).sample()
                action = int(action_t.item())
                obs, reward, terminated, truncated, _info = env.step(action)
                total_return += float(reward)
                scored += int(reward > 0)
                allowed += int(reward < 0)
                length += 1
                actions.append(action)
                if record:
                    rendered = env.render()
                    if rendered is not None:
                        frames.append(np.asarray(rendered, dtype=np.uint8).copy())
                done = bool(terminated or truncated)
                if hidden_next is not None:
                    hidden = hidden_next
                    if done:
                        hidden = torch.zeros_like(hidden)

        results.append(
            EpisodeResult(
                return_=total_return,
                length=length,
                scored=scored,
                allowed=allowed,
                perfect=bool(scored == 21 and allowed == 0),
                actions=actions,
                frames=frames,
            )
        )
    return results


def save_gif(frames: list[np.ndarray], path: str, *, duration_ms: int = 50) -> None:
    """Save rendered RGB frames as an animated GIF."""
    if not frames:
        return
    from PIL import Image

    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(duration_ms),
        loop=0,
        optimize=False,
    )
