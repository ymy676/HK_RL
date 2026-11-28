"""The PPO update: the clipped objective, the critic loss, and the optimiser loop.

The loss is the standard PPO formulation, applied to the existing actor-critic outputs and
the existing action distribution -- no new action space is invented and the network is not
changed to fit it.  A recurrent minibatch carries a ``sequence_mask``; every reduction below
is then a masked mean over real timesteps, so right-padding never dilutes a loss term.

    ratio        = exp(new_log_prob - old_log_prob)
    policy_loss  = -mean(min(ratio * advantage, clip(ratio, 1-eps, 1+eps) * advantage))
    value_loss   = mean((value - return)^2)                       (0.5 * mean by default form)
    loss         = policy_loss + value_coefficient * value_loss
                                - entropy_coefficient * entropy

``new_log_prob`` and ``entropy`` come from :meth:`~training.policy.BernoulliPolicy.evaluate`,
which reads the model's own nine logits; ``old_log_prob`` was stored when the action was
taken.  Value clipping is **off** unless ``clip_range_vf`` is configured.

======================================================================  ===============
what this module guarantees                                            where
======================================================================  ===============
every loss, log-probability, ratio, gradient is finite before the step  :func:`_require_finite`
the optimiser updates the training model and nothing else               ``PPOUpdater.__init__``
KL is checked per minibatch before the step; over-target is skipped     ``approx_kl``
a `LossOutput` is produced for the project's existing metrics path      :meth:`UpdateStats.as_loss_output`
======================================================================  ===============
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch

from hk_rl_env.rl.losses import LossOutput

from .config import PPOConfig
from .policy import BernoulliPolicy
from .rollout import RolloutBatch, RolloutBuffer, SequenceBatch

__all__ = ["PPOError", "PPOLossTerms", "UpdateStats", "compute_loss", "PPOUpdater"]


class PPOError(RuntimeError):
    """Raised when a PPO update cannot proceed safely (non-finite loss or gradient)."""


def _require_finite(name: str, value: torch.Tensor) -> float:
    """Assert a scalar tensor is finite and return it as a float.

    A non-finite loss, ratio or gradient means the update would corrupt the weights, so it is
    a hard error rather than something to log and carry on through.
    """
    scalar = float(value.detach().to(torch.float64).cpu())
    if not np.isfinite(scalar):
        raise PPOError(
            f"{name} is not finite ({scalar}); refusing to apply an update that would "
            "corrupt the weights"
        )
    return scalar


@dataclass
class PPOLossTerms:
    """One minibatch's loss, split into the parts that are backpropagated and the ones that
    are only watched."""

    loss: torch.Tensor
    policy_loss: torch.Tensor
    value_loss: torch.Tensor
    entropy: torch.Tensor
    approx_kl: torch.Tensor
    clip_fraction: torch.Tensor
    ratio_mean: torch.Tensor

    @property
    def terms(self) -> dict[str, float]:
        """The differentiable parts, as scalars (for reporting)."""
        return {
            "policy": _require_finite("policy loss", self.policy_loss),
            "value": _require_finite("value loss", self.value_loss),
        }

    @property
    def metrics(self) -> dict[str, float]:
        return {
            "entropy": _require_finite("entropy", self.entropy),
            "approx_kl": _require_finite("approximate KL", self.approx_kl),
            "clip_fraction": _require_finite("clip fraction", self.clip_fraction),
            "ratio_mean": _require_finite("mean ratio", self.ratio_mean),
        }

    def as_loss_output(self) -> LossOutput:
        """The project's own :class:`~hk_rl_env.rl.losses.LossOutput` view of this loss.

        Reusing the existing container means ``as_record("ppo/")`` and every metrics writer
        that already understands it work unchanged.
        """
        return LossOutput(
            total=_require_finite("total loss", self.loss),
            terms=self.terms,
            metrics=self.metrics,
        )


def compute_loss(
    policy: BernoulliPolicy,
    batch: RolloutBatch | SequenceBatch,
    *,
    config: PPOConfig,
) -> PPOLossTerms:
    """The PPO loss for one minibatch, with gradients attached.

    ``old_log_prob`` is the log-probability the *collecting* policy assigned, stored on the
    rollout at the moment the action was taken.  Everything else is scored under the current
    parameters, which is what makes ``ratio`` start at 1 for the first epoch.

    A recurrent minibatch carries a ``[B, T]`` ``sequence_mask``; its loss is reduced over
    real timesteps only, so right-padding does not dilute any term.  The i.i.d. path has no
    mask and uses plain means exactly as before.
    """
    mask = getattr(batch, "sequence_mask", None)
    hidden = getattr(batch, "hidden_in", None)
    output = policy.evaluate(batch.observations, hidden=hidden)
    new_log_prob = output.distribution.log_prob(batch.actions)
    if not torch.isfinite(new_log_prob).all():
        raise PPOError("the policy produced a non-finite log-probability")

    def reduce(value: torch.Tensor) -> torch.Tensor:
        if mask is None:
            return value.mean()
        weights = mask.to(torch.float32)
        return (value * weights).sum() / weights.sum().clamp_min(1.0)

    log_ratio = new_log_prob - batch.old_log_probs
    ratio = torch.exp(log_ratio)
    if not torch.isfinite(ratio).all():
        raise PPOError(
            "the importance ratio is not finite; the new and stored log-probabilities "
            "differ by far too much for a stable update"
        )

    surrogate = torch.min(
        ratio * batch.advantages,
        torch.clamp(ratio, 1.0 - config.clip_range, 1.0 + config.clip_range) * batch.advantages,
    )
    policy_loss = -reduce(surrogate)

    value = output.value
    if config.clip_range_vf is not None:
        clipped = batch.old_values + torch.clamp(
            value - batch.old_values, -config.clip_range_vf, config.clip_range_vf
        )
        value_loss = 0.5 * reduce(
            torch.max((value - batch.returns) ** 2, (clipped - batch.returns) ** 2)
        )
    else:
        value_loss = 0.5 * reduce((value - batch.returns) ** 2)

    entropy = reduce(output.distribution.entropy())
    # The k3 estimator: always non-negative, low variance, and the quantity PPO's
    # early-stopping rule is conventionally applied to.
    approx_kl = reduce((ratio - 1.0) - log_ratio)
    clip_fraction = reduce(
        (torch.abs(ratio - 1.0) > config.clip_range).to(torch.float32)
    )

    total = (
        policy_loss
        + config.value_coefficient * value_loss
        - config.entropy_coefficient * entropy
    )
    if not torch.isfinite(total):
        raise PPOError("the total loss is not finite")

    return PPOLossTerms(
        loss=total,
        policy_loss=policy_loss,
        value_loss=value_loss,
        entropy=entropy,
        approx_kl=approx_kl,
        clip_fraction=clip_fraction,
        ratio_mean=reduce(ratio),
    )


@dataclass
class UpdateStats:
    """What one :meth:`PPOUpdater.update` did."""

    epochs_completed: int
    minibatches: int
    policy_loss: float
    value_loss: float
    total_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float
    ratio_mean: float
    grad_norm: float
    learning_rate: float
    explained_variance: float
    early_stopped: bool
    duration_s: float
    stop_reason: str
    gpu_memory_mb: float | None = None
    #: Per-epoch mean approximate KL, in epoch order -- the early-stopping trail.
    kl_per_epoch: list[float] = field(default_factory=list)

    def as_loss_output(self, terms: dict[str, float] | None = None) -> LossOutput:
        """A :class:`~hk_rl_env.rl.losses.LossOutput` for the whole update."""
        return LossOutput(
            total=float(self.total_loss),
            terms=dict(
                terms
                or {
                    "policy": float(self.policy_loss),
                    "value": float(self.value_loss),
                }
            ),
            metrics={
                "entropy": float(self.entropy),
                "approx_kl": float(self.approx_kl),
                "clip_fraction": float(self.clip_fraction),
                "ratio_mean": float(self.ratio_mean),
                "grad_norm": float(self.grad_norm),
                "learning_rate": float(self.learning_rate),
                "explained_variance": float(self.explained_variance),
            },
        )

    def as_metrics(self, *, prefix: str = "ppo/") -> dict[str, float]:
        metrics: dict[str, float] = {
            f"{prefix}policy_loss": float(self.policy_loss),
            f"{prefix}value_loss": float(self.value_loss),
            f"{prefix}total_loss": float(self.total_loss),
            f"{prefix}entropy": float(self.entropy),
            f"{prefix}approx_kl": float(self.approx_kl),
            f"{prefix}clip_fraction": float(self.clip_fraction),
            f"{prefix}ratio_mean": float(self.ratio_mean),
            f"{prefix}grad_norm": float(self.grad_norm),
            f"{prefix}learning_rate": float(self.learning_rate),
            f"{prefix}explained_variance": float(self.explained_variance),
            f"{prefix}epochs_completed": float(self.epochs_completed),
            f"{prefix}minibatches": float(self.minibatches),
            f"{prefix}early_stopped": float(self.early_stopped),
            f"{prefix}duration_s": float(self.duration_s),
        }
        # The early-stopping trail.  ``kl_per_epoch`` is indexed because a metrics record is
        # flat scalars only (the JSONL writer casts every value to float), and the stop
        # reason is a one-hot for the same reason: ``ppo/stop_reason/target_kl`` is 1.0 on
        # the updates that stopped on KL, ``ppo/stop_reason/epochs_completed`` is 1.0 on the
        # ones that ran the configured epochs.
        for index, kl in enumerate(self.kl_per_epoch):
            metrics[f"{prefix}kl_epoch_{index}"] = float(kl)
        metrics[f"{prefix}stop_reason/{self.stop_reason}"] = 1.0
        if self.gpu_memory_mb is not None:
            metrics[f"{prefix}gpu_memory_mb"] = float(self.gpu_memory_mb)
        return metrics

    def as_dict(self) -> dict[str, Any]:
        return {
            "epochs_completed": self.epochs_completed,
            "minibatches": self.minibatches,
            "policy_loss": self.policy_loss,
            "value_loss": self.value_loss,
            "total_loss": self.total_loss,
            "entropy": self.entropy,
            "approx_kl": self.approx_kl,
            "clip_fraction": self.clip_fraction,
            "ratio_mean": self.ratio_mean,
            "grad_norm": self.grad_norm,
            "learning_rate": self.learning_rate,
            "explained_variance": self.explained_variance,
            "early_stopped": self.early_stopped,
            "stop_reason": self.stop_reason,
            "duration_s": self.duration_s,
            "gpu_memory_mb": self.gpu_memory_mb,
            "kl_per_epoch": list(self.kl_per_epoch),
        }


def explained_variance(values: np.ndarray, returns: np.ndarray) -> float:
    """``1 - Var(returns - values) / Var(returns)``, or ``nan``-free ``0.0`` when degenerate.

    Computed from the *pre-update* value estimates and the returns, which is the quantity
    that says whether the critic is explaining the return at all.
    """
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    returns = np.asarray(returns, dtype=np.float64).reshape(-1)
    if values.shape != returns.shape or values.size == 0:
        return 0.0
    residual = returns - values
    variance = float(np.var(returns))
    if variance <= 0.0:
        return 0.0
    explained = 1.0 - float(np.var(residual)) / variance
    return float(explained) if np.isfinite(explained) else 0.0


class PPOUpdater:
    """Runs the PPO epochs and minibatches over one rollout.

    The optimiser is constructed here, over ``policy.model.parameters()``, so the update can
    only ever move the training model.  Its state is part of the training checkpoint.
    """

    def __init__(
        self,
        policy: BernoulliPolicy,
        *,
        config: PPOConfig | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        seed: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.policy = policy
        self.config = config or PPOConfig()
        self.config.validate()
        self.clock = clock
        if optimizer is None:
            optimizer = torch.optim.Adam(
                policy.model.parameters(), lr=self.config.learning_rate
            )
        self.optimizer = optimizer
        self._rng = np.random.default_rng(seed)
        self.updates_applied = 0

    # ------------------------------------------------------------------ update
    def update(self, rollout: RolloutBuffer) -> UpdateStats:
        """Consume one rollout: ``n_epochs`` passes of ``minibatch_size``."""
        if len(rollout) == 0:
            raise PPOError("cannot update on an empty rollout")
        cfg = self.config
        if cfg.minibatch_size > len(rollout):
            raise PPOError(
                f"minibatch_size ({cfg.minibatch_size}) exceeds the rollout "
                f"({len(rollout)} transitions); lower one of them"
            )
        start = self.clock()
        self.policy.set_training_mode(True)
        recurrent = bool(getattr(self.policy, "is_recurrent", False))

        totals = {key: 0.0 for key in ("policy", "value", "total", "entropy", "kl",
                                       "clip", "ratio", "grad")}
        minibatches = 0
        kl_per_epoch: list[float] = []
        early_stopped = False
        stop_reason = "epochs_completed"
        epochs_done = 0

        for epoch in range(cfg.n_epochs):
            epoch_kl = 0.0
            epoch_batches = 0
            stopped = False
            if recurrent:
                batches = rollout.sequence_minibatches(
                    cfg.minibatch_size,
                    cfg.sequence_length,
                    rng=self._rng,
                    device=self.policy.device,
                    keys=self.policy.required_keys,
                )
            else:
                batches = rollout.minibatches(
                    cfg.minibatch_size,
                    rng=self._rng,
                    device=self.policy.device,
                    keys=self.policy.required_keys,
                )
            for batch in batches:
                terms = compute_loss(self.policy, batch, config=cfg)
                scalars = terms.metrics
                scalars.update(terms.terms)
                scalars["total"] = _require_finite("total loss", terms.loss)

                # Stop *before* applying a minibatch the current parameters are already too
                # far from the collecting policy for.  ``approx_kl`` is measured with the
                # current parameters, so it describes the drift the update has accumulated
                # so far; stepping first and checking afterwards (the previous order)
                # applied exactly the oversized update this rule exists to prevent.
                if (
                    cfg.target_kl is not None
                    and cfg.early_stop_on_kl
                    and scalars["approx_kl"] > cfg.target_kl
                ):
                    early_stopped = True
                    stopped = True
                    stop_reason = "target_kl"
                    break

                self.optimizer.zero_grad(set_to_none=True)
                terms.loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.policy.model.parameters(), cfg.max_grad_norm
                )
                grad_value = _require_finite(
                    "gradient norm", torch.as_tensor(grad_norm)
                )
                # A parameter gradient can be non-finite even when the loss is not; check
                # before the step, not after the weights are already broken.
                for name, parameter in self.policy.model.named_parameters():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise PPOError(
                            f"gradient for {name!r} is not finite; refusing to step"
                        )
                self.optimizer.step()

                totals["policy"] += scalars["policy"]
                totals["value"] += scalars["value"]
                totals["total"] += scalars["total"]
                totals["entropy"] += scalars["entropy"]
                totals["kl"] += scalars["approx_kl"]
                totals["clip"] += scalars["clip_fraction"]
                totals["ratio"] += scalars["ratio_mean"]
                totals["grad"] += grad_value
                minibatches += 1
                epoch_batches += 1
                epoch_kl += scalars["approx_kl"]

            epochs_done = epoch + 1
            if epoch_batches:
                kl_per_epoch.append(epoch_kl / epoch_batches)
            if stopped:
                break

        self.updates_applied += 1
        divisor = max(1, minibatches)
        duration = max(0.0, self.clock() - start)
        stats = UpdateStats(
            epochs_completed=epochs_done,
            minibatches=minibatches,
            policy_loss=totals["policy"] / divisor,
            value_loss=totals["value"] / divisor,
            total_loss=totals["total"] / divisor,
            entropy=totals["entropy"] / divisor,
            approx_kl=totals["kl"] / divisor,
            clip_fraction=totals["clip"] / divisor,
            ratio_mean=totals["ratio"] / divisor,
            grad_norm=totals["grad"] / divisor,
            learning_rate=float(self.optimizer.param_groups[0]["lr"]),
            explained_variance=explained_variance(rollout.values, rollout.returns),
            early_stopped=early_stopped,
            duration_s=duration,
            stop_reason=stop_reason,
            gpu_memory_mb=self._gpu_memory_mb(),
            kl_per_epoch=kl_per_epoch,
        )
        return stats

    # ------------------------------------------------------------------ details
    def _gpu_memory_mb(self) -> float | None:
        if self.policy.device.type != "cuda":  # pragma: no cover - no GPU here
            return None
        if not torch.cuda.is_available():  # pragma: no cover - defensive
            return None
        return float(torch.cuda.max_memory_allocated(self.policy.device) / (1024.0 * 1024.0))
