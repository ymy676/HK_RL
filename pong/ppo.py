"""Rollout collection, GAE and the PPO update for Pong.

The algorithm is the same clipped-objective PPO the HK trainer uses, with the action
distribution changed to the one Pong requires: the actor's six logits define a
``torch.distributions.Categorical`` instead of nine independent Bernoulli slots, and the
joint log-probability / entropy are that distribution's.

Recurrence
----------
A rollout chunk is ``n_envs`` contiguous sequences of ``rollout_len`` decisions.  The GRU
state at the start of the chunk is stored, and every PPO epoch replays the chunk from that
state.  Episode boundaries inside the chunk are carried as a ``resets`` mask so the hidden
state is zeroed at the first step of a new episode in both collection and the update; an
advantage is likewise never propagated across a terminal step.  This is truncated BPTT with
a chunk length of ``rollout_len`` --- the standard recurrent-PPO arrangement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .config import PongConfig
from .model import PongActorCritic

__all__ = [
    "PongRollout",
    "collect_rollout",
    "compute_gae",
    "ppo_update",
    "explained_variance",
]


@dataclass
class PongRollout:
    """One sampling phase, stored time-major.

    ``frames`` is ``[T, N, C, H, W]`` uint8; the rest are ``[T, N]``.  ``hidden0`` is the
    ``[layers, N, hidden]`` GRU state before the first decision (``None`` without a GRU).
    ``last_values`` bootstraps the last step of each environment's chunk.
    """

    frames: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    hidden0: torch.Tensor | None
    last_values: np.ndarray
    last_dones: np.ndarray
    episodes: list[dict[str, float]] = field(default_factory=list)

    @property
    def n_envs(self) -> int:
        return int(self.frames.shape[1])

    @property
    def rollout_len(self) -> int:
        return int(self.frames.shape[0])


def _to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return tensor.to(device=device, non_blocking=False)


def collect_rollout(
    model: PongActorCritic,
    vec_env: Any,
    obs: np.ndarray,
    hidden: torch.Tensor | None,
    cfg: PongConfig,
    device: torch.device,
) -> tuple[PongRollout, np.ndarray, torch.Tensor | None]:
    """Collect ``n_envs * rollout_len`` decisions under the current policy.

    Returns the rollout, the observation after the last decision (the next chunk starts
    here) and the GRU state after the last decision, already zeroed wherever an episode
    ended.
    """
    n_envs = int(cfg.n_envs)
    rollout_len = int(cfg.rollout_len)
    frames_hist: list[np.ndarray] = []
    actions_hist: list[np.ndarray] = []
    logp_hist: list[np.ndarray] = []
    value_hist: list[np.ndarray] = []
    reward_hist: list[np.ndarray] = []
    done_hist: list[np.ndarray] = []

    ep_returns = np.zeros(n_envs, dtype=np.float64)
    ep_lengths = np.zeros(n_envs, dtype=np.int64)
    ep_scored = np.zeros(n_envs, dtype=np.int64)
    ep_allowed = np.zeros(n_envs, dtype=np.int64)
    episodes: list[dict[str, float]] = []

    hidden0 = None if hidden is None else hidden.detach().cpu().clone()

    model.eval()
    with torch.no_grad():
        for _ in range(rollout_len):
            frames = _to_device(torch.as_tensor(obs, dtype=torch.uint8), device)
            logits, value, hidden_next = model(frames, hidden)
            distribution = Categorical(logits=logits)
            action = distribution.sample()
            log_prob = distribution.log_prob(action)

            action_np = action.detach().cpu().numpy().astype(np.int64)
            next_obs, rewards, terminated, truncated, _infos = vec_env.step(action_np)
            rewards = np.asarray(rewards, dtype=np.float32)
            dones = np.logical_or(terminated, truncated)
            dones = np.asarray(dones, dtype=bool)

            frames_hist.append(np.array(obs, dtype=np.uint8, copy=True))
            actions_hist.append(action_np)
            logp_hist.append(log_prob.detach().cpu().numpy().astype(np.float32))
            value_hist.append(value.reshape(-1).detach().cpu().numpy().astype(np.float32))
            reward_hist.append(rewards.copy())
            done_hist.append(dones.copy())

            ep_returns += rewards
            ep_lengths += 1
            ep_scored += (rewards > 0).astype(np.int64)
            ep_allowed += (rewards < 0).astype(np.int64)
            for index in np.flatnonzero(dones):
                episodes.append(
                    {
                        "return": float(ep_returns[index]),
                        "length": int(ep_lengths[index]),
                        "scored": int(ep_scored[index]),
                        "allowed": int(ep_allowed[index]),
                        "perfect": float(ep_scored[index] == 21 and ep_allowed[index] == 0),
                    }
                )
                ep_returns[index] = 0.0
                ep_lengths[index] = 0
                ep_scored[index] = 0
                ep_allowed[index] = 0

            if hidden_next is not None:
                keep = torch.as_tensor(~dones, device=device, dtype=hidden_next.dtype)
                hidden = hidden_next * keep.view(1, n_envs, 1)
            else:
                hidden = None
            obs = next_obs

        # Bootstrap value for the last decision of each sequence.  If the last step ended
        # the episode, GAE masks this value out (next_nonterminal = 0).
        last_frames = _to_device(torch.as_tensor(obs, dtype=torch.uint8), device)
        _logits, last_value, _hidden = model(last_frames, hidden)
        last_values = last_value.reshape(-1).detach().cpu().numpy().astype(np.float32)

    rollout = PongRollout(
        frames=np.stack(frames_hist, axis=0),
        actions=np.stack(actions_hist, axis=0),
        log_probs=np.stack(logp_hist, axis=0),
        values=np.stack(value_hist, axis=0),
        rewards=np.stack(reward_hist, axis=0),
        dones=np.stack(done_hist, axis=0),
        hidden0=hidden0,
        last_values=last_values,
        last_dones=np.asarray(done_hist[-1], dtype=bool).copy(),
        episodes=episodes,
    )
    return rollout, obs, hidden


def compute_gae(
    rollout: PongRollout,
    *,
    gamma: float,
    gae_lambda: float,
    normalize_advantages: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE over ``[N, T]`` arrays.

    ``done_t`` means the transition ended the episode, so:
    ``next_nonterminal_t = 1 - done_t`` and
    ``delta_t = r_t + gamma * V_{t+1} * next_nonterminal_t - V_t``.
    Advantages propagate backwards only across ``next_nonterminal``.
    """
    rewards = np.asarray(rollout.rewards, dtype=np.float64).T  # [N, T]
    values = np.asarray(rollout.values, dtype=np.float64).T
    dones = np.asarray(rollout.dones, dtype=bool).T
    n_envs, length = rewards.shape

    advantages = np.zeros((n_envs, length), dtype=np.float64)
    running = np.zeros(n_envs, dtype=np.float64)
    for t in range(length - 1, -1, -1):
        next_nonterminal = 1.0 - dones[:, t].astype(np.float64)
        if t == length - 1:
            next_values = np.asarray(rollout.last_values, dtype=np.float64)
        else:
            next_values = values[:, t + 1]
        delta = rewards[:, t] + gamma * next_values * next_nonterminal - values[:, t]
        running = delta + gamma * gae_lambda * next_nonterminal * running
        advantages[:, t] = running

    returns = advantages + values
    if not np.isfinite(advantages).all() or not np.isfinite(returns).all():
        raise RuntimeError("GAE produced a non-finite advantage or return")

    if normalize_advantages:
        std = float(advantages.std())
        mean = float(advantages.mean())
        if not np.isfinite(std):
            raise RuntimeError("advantage standard deviation is not finite")
        if std > 1.0e-8:
            advantages = (advantages - mean) / (std + 1.0e-8)
        else:
            advantages = advantages - mean
    return advantages, returns


def explained_variance(predictions: np.ndarray, targets: np.ndarray) -> float:
    """``1 - Var(target - prediction) / Var(target)``; 0 when the target has no variance."""
    pred = np.asarray(predictions, dtype=np.float64).reshape(-1)
    target = np.asarray(targets, dtype=np.float64).reshape(-1)
    var_target = float(target.var())
    if var_target < 1.0e-12:
        return 0.0
    return float(1.0 - (target - pred).var() / var_target)


def _require_finite(name: str, value: torch.Tensor) -> float:
    scalar = float(value.detach().to(torch.float64).cpu())
    if not np.isfinite(scalar):
        raise RuntimeError(f"{name} is not finite ({scalar}); refusing to apply the update")
    return scalar


def ppo_update(
    model: PongActorCritic,
    optimizer: torch.optim.Optimizer,
    rollout: PongRollout,
    advantages: np.ndarray,
    returns: np.ndarray,
    *,
    cfg: PongConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    """One PPO update over the whole rollout, replaying sequences from their hidden states."""
    n_envs = rollout.n_envs

    frames_np = np.ascontiguousarray(rollout.frames)
    frames = torch.from_numpy(frames_np).permute(1, 0, *range(2, frames_np.ndim))
    frames = _to_device(frames, device)
    actions = _to_device(
        torch.from_numpy(np.ascontiguousarray(rollout.actions.T)).long(), device
    )
    old_log_probs = _to_device(
        torch.from_numpy(np.ascontiguousarray(rollout.log_probs.T)).float(), device
    )
    old_values = _to_device(
        torch.from_numpy(np.ascontiguousarray(rollout.values.T)).float(), device
    )
    returns_t = _to_device(torch.from_numpy(np.ascontiguousarray(returns)).float(), device)
    advantages_t = _to_device(
        torch.from_numpy(np.ascontiguousarray(advantages)).float(), device
    )
    dones = torch.from_numpy(np.ascontiguousarray(rollout.dones.T.astype(bool)))
    resets = torch.zeros_like(dones)
    resets[:, 1:] = dones[:, :-1]
    resets = _to_device(resets, device)
    hidden0 = rollout.hidden0
    if hidden0 is not None:
        hidden0 = hidden0.to(device=device)

    model.train()
    policy_losses: list[float] = []
    value_losses: list[float] = []
    entropies: list[float] = []
    kls: list[float] = []
    clip_fractions: list[float] = []
    grad_norms: list[float] = []
    epochs_run = 0

    for _epoch in range(int(cfg.epochs)):
        epochs_run += 1
        order = np.asarray(rng.permutation(n_envs), dtype=np.int64)
        epoch_kl = 0.0
        epoch_batches = 0
        for start in range(0, n_envs, int(cfg.minibatch_envs)):
            index = order[start : start + int(cfg.minibatch_envs)]
            if index.size == 0:
                continue
            index_t = torch.as_tensor(index, device=device)
            mb_frames = frames.index_select(0, index_t)
            mb_actions = actions.index_select(0, index_t)
            mb_old_logp = old_log_probs.index_select(0, index_t)
            mb_returns = returns_t.index_select(0, index_t)
            mb_adv = advantages_t.index_select(0, index_t)
            mb_resets = resets.index_select(0, index_t)
            mb_hidden = None if hidden0 is None else hidden0.index_select(1, index_t)

            logits, values, _hidden = model.forward_sequence(
                mb_frames, mb_hidden, mb_resets
            )
            values = values.squeeze(-1)
            distribution = Categorical(logits=logits)
            new_logp = distribution.log_prob(mb_actions)
            entropy = distribution.entropy().mean()

            ratio = torch.exp(new_logp - mb_old_logp)
            unclipped = ratio * mb_adv
            clipped = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * mb_adv
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = 0.5 * ((values - mb_returns) ** 2).mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

            if not torch.isfinite(loss):
                raise RuntimeError("PPO loss is not finite; refusing to apply the update")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - (new_logp - mb_old_logp)).mean()
                clip_fraction = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()
            policy_losses.append(_require_finite("policy loss", policy_loss))
            value_losses.append(_require_finite("value loss", value_loss))
            entropies.append(_require_finite("entropy", entropy))
            kls.append(_require_finite("approx KL", approx_kl))
            clip_fractions.append(_require_finite("clip fraction", clip_fraction))
            grad_norms.append(float(grad_norm.detach().cpu()))
            epoch_kl += kls[-1]
            epoch_batches += 1

        if cfg.target_kl is not None and epoch_batches and epoch_kl / epoch_batches > 1.5 * cfg.target_kl:
            break

    model.eval()
    return {
        "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
        "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
        "clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else 0.0,
        "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "explained_variance": explained_variance(
            old_values.detach().cpu().numpy(), returns
        ),
        "epochs_run": float(epochs_run),
    }
