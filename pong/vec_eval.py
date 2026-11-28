"""Vectorised evaluation of a Pong checkpoint.

The training-time evaluator is deliberately single-env and simple; for a large sample (does
this policy ever produce a 21-0?) that is needlessly slow.  This script runs the same
deterministic policy over ``--envs`` Pong instances in lockstep, so 100 games take seconds
rather than many minutes.

    python -m pong.vec_eval runs/pong/pixel_400k_final/best.pt --episodes 100
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import torch

from .env import make_vec_env
from .model import PongActorCritic
from .train import build_model, config_from_dict, load_checkpoint

__all__ = ["evaluate_vectorized", "main"]


def evaluate_vectorized(
    model: PongActorCritic,
    vec_env: Any,
    *,
    episodes: int,
    device: torch.device,
    max_steps: int = 30_000,
) -> list[dict[str, Any]]:
    """Run ``episodes`` deterministic games across the vector env and return per-game stats."""
    n_envs = int(vec_env.num_envs)
    obs, _info = vec_env.reset(seed=90_001)
    hidden = model.initial_hidden(n_envs, device=device)
    returns = np.zeros(n_envs, dtype=np.float64)
    scored = np.zeros(n_envs, dtype=np.int64)
    allowed = np.zeros(n_envs, dtype=np.int64)
    lengths = np.zeros(n_envs, dtype=np.int64)
    results: list[dict[str, Any]] = []

    model.eval()
    with torch.no_grad():
        while len(results) < int(episodes):
            frames = torch.as_tensor(obs, dtype=torch.uint8, device=device)
            logits, _value, hidden_next = model(frames, hidden)
            actions = torch.argmax(logits, dim=-1).detach().cpu().numpy().astype(np.int64)
            next_obs, rewards, terminated, truncated, _infos = vec_env.step(actions)
            rewards = np.asarray(rewards, dtype=np.float64)
            dones = np.logical_or(terminated, truncated)

            returns += rewards
            scored += (rewards > 0).astype(np.int64)
            allowed += (rewards < 0).astype(np.int64)
            lengths += 1

            for index in np.flatnonzero(dones):
                results.append(
                    {
                        "return": float(returns[index]),
                        "scored": int(scored[index]),
                        "allowed": int(allowed[index]),
                        "length": int(lengths[index]),
                        "perfect": bool(scored[index] == 21 and allowed[index] == 0),
                    }
                )
                returns[index] = 0.0
                scored[index] = 0
                allowed[index] = 0
                lengths[index] = 0

            if hidden_next is not None:
                keep = torch.as_tensor(~dones, device=device, dtype=hidden_next.dtype)
                hidden = hidden_next * keep.view(1, n_envs, 1)
            obs = next_obs

            if lengths.max() >= int(max_steps):
                raise RuntimeError("an evaluation episode exceeded max_steps without ending")

    return results[: int(episodes)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--envs", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=None, help="optional JSON file for per-game results")
    args = parser.parse_args(argv)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    payload = load_checkpoint(args.checkpoint, device)
    cfg = config_from_dict(payload["config"])
    model = build_model(cfg).to(device)
    model.load_state_dict(payload["model"])

    vec_env = make_vec_env(
        max(1, int(args.envs)),
        seed=90_001,
        obs_mode=cfg.obs_mode,
        env_id=cfg.env_id,
        frame_skip=cfg.frame_skip,
        screen_size=cfg.screen_size,
        stack=cfg.stack,
        sticky_actions=cfg.sticky_actions,
        clip_reward=cfg.clip_reward,
    )
    try:
        results = evaluate_vectorized(
            model, vec_env, episodes=args.episodes, device=device, max_steps=cfg.eval_max_steps
        )
    finally:
        vec_env.close()

    returns = np.asarray([r["return"] for r in results], dtype=np.float64)
    summary = {
        "checkpoint": args.checkpoint,
        "step": int(payload["step"]),
        "eval_games": len(results),
        "eval_mean_return": float(returns.mean()),
        "eval_min_return": float(returns.min()),
        "eval_max_return": float(returns.max()),
        "eval_wins": int(sum(1 for r in results if r["scored"] == 21)),
        "eval_perfect_games": int(sum(1 for r in results if r["perfect"])),
        "eval_best_scored": int(max(r["scored"] for r in results)),
        "eval_best_allowed": int(min(r["allowed"] for r in results)),
        "eval_mean_scored": float(np.mean([r["scored"] for r in results])),
        "eval_mean_allowed": float(np.mean([r["allowed"] for r in results])),
        "eval_mean_length": float(np.mean([r["length"] for r in results])),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"summary": summary, "games": results}, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
