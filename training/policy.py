"""The action distribution: one independent Bernoulli per action slot.

The model returns **raw logits**, one per binary button key, and applies no activation
(:mod:`model.actor_critic`).  This module turns them into a distribution: a
:class:`torch.distributions.Bernoulli` per key, wrapped in
:class:`torch.distributions.Independent` so the slots are one sample with one joint
log-probability and one joint entropy.

That choice is forced by the environment, not invented here: the action space is
``MultiBinary(9)`` -- eight independent level-based button keys plus the ``noop`` mask, a
``1`` holding a button until a later command sends ``0`` -- and the model emits exactly nine
logits for it.  A categorical distribution over a hand-written action table would represent
less than the game accepts, so there is no action table to build one from.

Recurrent state is **caller-owned**.  When the model has a GRU, ``act(..., hidden=...)``
takes the state in and returns it on the :class:`PolicyStep` as ``hidden_in``/``hidden_out``;
the policy stores none of it, so several environments can drive the same policy concurrently.

Two mode rules, stated because they matter for PPO correctness:

* :meth:`BernoulliPolicy.act` always runs under ``torch.no_grad()`` in **eval** mode (dropout
  off) and restores the previous mode, so the stored ``old_log_prob`` is a deterministic
  function of the weights that produced it.
* :meth:`BernoulliPolicy.evaluate` runs in whatever mode the model is in; the trainer sets
  ``train()`` for the update, which is the usual PPO arrangement (the ratio then carries the
  small dropout-induced deviation every implementation of this kind has).

Logits are clamped symmetrically before the distribution so a saturated actor cannot produce
an infinite log-probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from hk_rl_env.action.spec import NOOP_INDEX
from model import HollowKnightActorCritic

from .tensors import single_observation_tensors, stacked_observation_tensors, to_device

__all__ = ["PolicyStep", "ActorCriticOutput", "NoopMaskedBernoulli", "BernoulliPolicy"]


class NoopMaskedBernoulli(torch.distributions.Distribution):
    """Conditional Bernoulli distribution where the ``noop`` bit gates the other buttons.

    In Hollow Knight's action space (``hk_rl_env.action.spec``), bit ``NOOP_INDEX`` (8) is
    a mask: when set, all eight button keys are released and ignored by the environment.
    Scoring them as independent Bernoullis injects random gradient noise and entropy
    pressure into buttons that were never executed.

    This distribution applies the exact chain rule on the same nine actor logits:

    * ``a_noop ~ Bernoulli(sigmoid(z_noop))``
    * if ``a_noop == 1``, the other buttons are masked to ``0`` and contribute ``0`` to
      ``log_prob``;
    * if ``a_noop == 0``, each button ``i != noop`` is sampled independently from
      ``Bernoulli(sigmoid(z_i))``;
    * exact Shannon entropy is ``H(noop) + (1 - P(noop=1)) * sum_{i != noop} H(button_i)``.
    """

    arg_constraints: dict[str, Any] = {}
    has_rsample = False

    def __init__(
        self,
        logits: torch.Tensor,
        *,
        noop_index: int = NOOP_INDEX,
        validate_args: bool | None = None,
    ) -> None:
        self.logits = logits
        self.noop_index = int(noop_index)
        num_actions = int(logits.shape[-1])
        self._button_indices = tuple(i for i in range(num_actions) if i != self.noop_index)
        self._noop_dist = torch.distributions.Bernoulli(
            logits=logits[..., self.noop_index], validate_args=validate_args
        )
        self._button_dist = torch.distributions.Bernoulli(
            logits=logits[..., self._button_indices], validate_args=validate_args
        )
        super().__init__(
            batch_shape=logits.shape[:-1],
            event_shape=torch.Size([num_actions]),
            validate_args=validate_args,
        )

    def sample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        noop = self._noop_dist.sample(sample_shape)
        buttons = self._button_dist.sample(sample_shape)
        active = (1.0 - noop).unsqueeze(-1)
        masked_buttons = buttons * active
        out = torch.zeros(
            (*noop.shape, self.event_shape[0]),
            dtype=masked_buttons.dtype,
            device=masked_buttons.device,
        )
        out[..., self._button_indices] = masked_buttons
        out[..., self.noop_index] = noop
        return out

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        noop_bit = value[..., self.noop_index]
        button_bits = value[..., self._button_indices]
        lp_noop = self._noop_dist.log_prob(noop_bit)
        lp_buttons = self._button_dist.log_prob(button_bits).sum(dim=-1)
        return lp_noop + (1.0 - noop_bit) * lp_buttons

    def entropy(self) -> torch.Tensor:
        p_active = 1.0 - self._noop_dist.probs
        ent_noop = self._noop_dist.entropy()
        ent_buttons = self._button_dist.entropy().sum(dim=-1)
        return ent_noop + p_active * ent_buttons


@dataclass(frozen=True)
class PolicyStep:
    """One action chosen from one observation, with everything PPO must remember."""

    #: The chosen action, ``int64``, length 9 -- exactly what ``env.step`` accepts.
    action: np.ndarray
    #: Joint log-probability of that action under the current policy.
    log_prob: float
    #: The critic's estimate of the state's value.
    value: float
    #: Joint entropy of the distribution the action was drawn from.
    entropy: float
    #: True when the action was the distribution's mode rather than a sample.
    deterministic: bool
    #: Recurrent state fed to the model for this step, CPU float32 ``[layers, 1, hidden]``.
    hidden_in: torch.Tensor | None = None
    #: Recurrent state produced for the next step, CPU float32 ``[layers, 1, hidden]``.
    hidden_out: torch.Tensor | None = None


@dataclass(frozen=True)
class ActorCriticOutput:
    """A batched policy evaluation: distribution, value and the raw logits behind them."""

    distribution: torch.distributions.Distribution
    value: torch.Tensor  # [B] for one frame, [B, T] for a sequence
    logits: torch.Tensor  # [B, num_actions] or [B, T, num_actions]


class BernoulliPolicy:
    """The PPO policy over the actor-critic's logits.

    Parameters
    ----------
    model:
        A :class:`~model.actor_critic.HollowKnightActorCritic`.  Its architecture is never
        touched; the policy only reads its outputs.
    device:
        Where inference and training happen.  One device for both, which is the simplest
        correct arrangement the existing model supports.
    logit_clamp:
        Symmetric clamp applied to the logits (see the module docstring).
    """

    def __init__(
        self,
        model: HollowKnightActorCritic,
        *,
        device: torch.device | str = "cpu",
        logit_clamp: float = 20.0,
        mask_noop: bool = False,
    ) -> None:
        if logit_clamp <= 0:
            raise ValueError(f"logit_clamp must be > 0, got {logit_clamp}")
        self.model = model
        self.device = torch.device(device)
        self.logit_clamp = float(logit_clamp)
        self.mask_noop = bool(mask_noop)
        self.num_actions = int(model.num_actions)
        self._uses_noop_mask = self.mask_noop and self.num_actions > NOOP_INDEX
        #: Which version of the weights this policy currently is.  Bumped only by
        #: :meth:`publish`, between rollouts -- never during one.  The collector records it
        #: when a rollout begins and refuses to keep collecting if it changes, which is what
        #: makes "one rollout, one policy version" a checked invariant rather than a
        #: convention.
        self.policy_version = 0
        self.model.to(self.device)

    # ------------------------------------------------------------------ versioning
    def publish(self) -> int:
        """Declare the weights as updated.  Returns the new policy version."""
        self.policy_version += 1
        return self.policy_version

    # ------------------------------------------------------------------ contract
    @property
    def required_keys(self) -> tuple[str, ...]:
        """The observation keys this policy's forward pass needs (from the model)."""
        return tuple(self.model.required_keys())

    @property
    def is_recurrent(self) -> bool:
        """True when the model carries a GRU and each step needs a hidden state."""
        config = getattr(self.model, "config", None)
        return bool(getattr(config, "use_gru", False))

    def set_training_mode(self, training: bool) -> None:
        self.model.train(training)

    @property
    def training_mode(self) -> bool:
        return bool(self.model.training)

    # ------------------------------------------------------------------ sampling
    def act(
        self,
        observation: Mapping[str, np.ndarray],
        *,
        deterministic: bool = False,
        hidden: torch.Tensor | None = None,
    ) -> PolicyStep:
        """Choose one action for one single-frame observation.

        ``hidden`` carries the recurrent state in and out.  It is caller-owned and never
        stored on the policy, so several environments can be driven concurrently; the model
        moves it to its own device if it arrived on the CPU.

        Runs under ``torch.no_grad()`` in eval mode and restores the previous mode, so
        collecting a rollout can never leave the model in training mode by accident -- and
        can never leave it in eval mode either, if the caller wanted otherwise.
        """
        tensors = to_device(
            single_observation_tensors(observation, keys=self.required_keys), self.device
        )
        if self.is_recurrent and hidden is None:
            hidden = self.model.initial_hidden(1, device=self.device)
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                logits, value, hidden_out = self.model(tensors, hidden)
                distribution = self.distribution(logits)
                if deterministic:
                    action = self._deterministic_tensor(logits)
                else:
                    action = distribution.sample().to(torch.int64)
                log_prob = distribution.log_prob(action.to(torch.float32))
                entropy = distribution.entropy()
        finally:
            self.set_training_mode(was_training)

        def _cpu(state: torch.Tensor | None) -> torch.Tensor | None:
            return self._cpu_state(state)

        return PolicyStep(
            action=action.reshape(-1).to(torch.int64).cpu().numpy().astype(np.int64),
            log_prob=float(log_prob.reshape(-1)[0].item()),
            value=float(value.reshape(-1)[0].item()),
            entropy=float(entropy.reshape(-1)[0].item()),
            deterministic=bool(deterministic),
            hidden_in=_cpu(hidden),
            hidden_out=_cpu(hidden_out),
        )

    def act_batch(
        self,
        observations: Sequence[Mapping[str, np.ndarray]],
        *,
        hidden: Sequence[torch.Tensor | None] | None = None,
        deterministic: bool = False,
    ) -> list[PolicyStep]:
        """Choose one action per single-frame observation in one forward.

        ``hidden`` is a per-row sequence of ``[layers, 1, hidden]`` states; a ``None`` row
        starts from zero.  The returned list is in the input order and each step carries its
        own CPU hidden slice, so the rollout stores the same ``[layers, 1, hidden]`` shape
        the single-frame path produces.
        """
        if not observations:
            raise ValueError("act_batch needs at least one observation")
        batch = len(observations)
        tensors = to_device(
            stacked_observation_tensors(observations, keys=self.required_keys), self.device
        )
        hidden_in = self._stack_hidden(hidden, batch)
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.inference_mode():
                logits, value, hidden_out = self.model(tensors, hidden_in)
                distribution = self.distribution(logits)
                if deterministic:
                    action = self._deterministic_tensor(logits)
                else:
                    action = distribution.sample().to(torch.int64)
                log_prob = distribution.log_prob(action.to(torch.float32))
                entropy = distribution.entropy()
        finally:
            self.set_training_mode(was_training)

        # Every ``.cpu()`` costs a host synchronisation, and this path runs once per
        # decision.  Collect the per-step floats -- the three scalars and any recurrent
        # state -- into one buffer and transfer it once, and the actions in a second
        # transfer: two host reads instead of six.  The buffer keeps the widest dtype of
        # its pieces (float32 for the shipped model), so no value is narrowed.
        pieces = [
            log_prob.reshape(-1),
            value.reshape(-1),
            entropy.reshape(-1),
        ]
        for state in (hidden_in, hidden_out):
            if state is not None:
                pieces.append(state.reshape(-1))
        dtype = torch.float32
        for piece in pieces:
            dtype = torch.promote_types(dtype, piece.dtype)
        flat = torch.cat([piece.to(dtype) for piece in pieces]).cpu().numpy()
        actions = action.reshape(batch, -1).to(torch.int64).cpu().numpy()

        cursor = 0

        def take(count: int) -> np.ndarray:
            nonlocal cursor
            chunk = flat[cursor : cursor + count]
            cursor += count
            return chunk

        def take_state(state: torch.Tensor) -> torch.Tensor:
            count = int(state.numel())
            return torch.from_numpy(take(count).reshape(tuple(state.shape)).copy())

        log_probs = take(batch)
        values = take(batch)
        entropies = take(batch)
        hidden_in_cpu = None if hidden_in is None else take_state(hidden_in)
        hidden_out_cpu = None if hidden_out is None else take_state(hidden_out)

        steps: list[PolicyStep] = []
        for index in range(batch):
            steps.append(
                PolicyStep(
                    action=actions[index],
                    log_prob=float(log_probs[index]),
                    value=float(values[index]),
                    entropy=float(entropies[index]),
                    deterministic=bool(deterministic),
                    hidden_in=(
                        None
                        if hidden_in_cpu is None
                        else hidden_in_cpu[:, index : index + 1, :]
                    ),
                    hidden_out=(
                        None
                        if hidden_out_cpu is None
                        else hidden_out_cpu[:, index : index + 1, :]
                    ),
                )
            )
        return steps

    def _stack_hidden(
        self,
        hidden: Sequence[torch.Tensor | None] | None,
        batch: int,
    ) -> torch.Tensor | None:
        """Per-row states -> ``[layers, batch, hidden]`` for one batched forward."""
        if not self.is_recurrent:
            if hidden is not None and any(state is not None for state in hidden):
                raise ValueError(
                    "a hidden state was provided but the model has no recurrent layer"
                )
            return None
        provided = [state for state in (hidden or ()) if state is not None]
        if not provided:
            return self.model.initial_hidden(batch, device=self.device)
        if hidden is None or len(hidden) != batch:
            raise ValueError(
                f"hidden must carry one entry per observation ({batch}), got "
                f"{0 if hidden is None else len(hidden)}"
            )
        first = provided[0]
        if first.ndim != 3 or first.shape[1] != 1:
            raise ValueError(
                "each hidden state must have shape [layers, 1, hidden], got "
                f"{tuple(first.shape)}"
            )
        layers, _, width = first.shape
        stacked = torch.zeros(
            layers, batch, width, dtype=first.dtype, device=self.device
        )
        for index, state in enumerate(hidden):
            if state is not None:
                stacked[:, index : index + 1, :] = state.to(
                    device=self.device, dtype=stacked.dtype
                )
        return stacked

    @staticmethod
    def _cpu_state(state: torch.Tensor | None) -> torch.Tensor | None:
        if state is None:
            return None
        return state.detach().to(device="cpu", dtype=torch.float32)

    # ------------------------------------------------------------------ scoring
    def distribution(self, logits: torch.Tensor) -> torch.distributions.Distribution:
        """The action distribution for ``[B, num_actions]`` or ``[B, T, num_actions]`` logits."""
        if logits.ndim not in (2, 3) or logits.shape[-1] != self.num_actions:
            raise ValueError(
                f"actor logits must have shape [B, {self.num_actions}] or "
                f"[B, T, {self.num_actions}], got {tuple(logits.shape)}"
            )
        clamped = torch.clamp(logits, -self.logit_clamp, self.logit_clamp)
        if self._uses_noop_mask:
            return NoopMaskedBernoulli(clamped, noop_index=NOOP_INDEX)
        return torch.distributions.Independent(
            torch.distributions.Bernoulli(logits=clamped), 1
        )

    def _deterministic_tensor(self, logits: torch.Tensor) -> torch.Tensor:
        clamped = torch.clamp(logits, -self.logit_clamp, self.logit_clamp)
        action = (clamped > 0).to(torch.int64)
        if self._uses_noop_mask:
            active = (action[..., NOOP_INDEX] == 0).to(torch.int64).unsqueeze(-1)
            noop_col = action[..., NOOP_INDEX : NOOP_INDEX + 1]
            action = action * active
            action[..., NOOP_INDEX : NOOP_INDEX + 1] = noop_col
        return action

    def evaluate(
        self,
        observation_tensors: Mapping[str, torch.Tensor],
        *,
        hidden: torch.Tensor | None = None,
    ) -> ActorCriticOutput:
        """Score a batch of observations under the *current* parameters, with gradients.

        The model is used in whatever mode it is in; the caller decides (the trainer sets
        ``train()`` for the update and ``eval()`` for rollout collection).  ``value`` is
        ``[B]`` for a single-frame batch and ``[B, T]`` for a sequence.
        """
        logits, value, _hidden_out = self.model(observation_tensors, hidden)
        return ActorCriticOutput(
            distribution=self.distribution(logits),
            value=value.squeeze(-1),
            logits=logits,
        )

    def values(
        self,
        observation_tensors: Mapping[str, torch.Tensor],
        *,
        hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The critic's value estimates for a batch, without gradients (eval mode).

        Used for the bootstrap value of a genuinely truncated transition, which is read from
        the transition's own next observation and never from a discarded one.  ``hidden`` is
        the state that follows the truncated step.
        """
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                _logits, value, _hidden_out = self.model(observation_tensors, hidden)
        finally:
            self.set_training_mode(was_training)
        return value.squeeze(-1)

    # ------------------------------------------------------------------ helpers
    def deterministic_actions(
        self,
        observation_tensors: Mapping[str, torch.Tensor],
        *,
        hidden: torch.Tensor | None = None,
    ) -> np.ndarray:
        """The argmax action for a batch, as an ``int64`` array of shape ``[B, num_actions]``."""
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                logits, _value, _hidden_out = self.model(observation_tensors, hidden)
        finally:
            self.set_training_mode(was_training)
        return self._deterministic_tensor(logits).cpu().numpy()

    def __call__(self, observation: Mapping[str, Any]) -> PolicyStep:  # pragma: no cover - sugar
        return self.act(observation)


def actions_to_array(actions: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
    """Stack a sequence of action vectors into a ``[B, ACTION_DIM]`` int64 array."""
    return np.stack([np.asarray(a, dtype=np.int64).reshape(-1) for a in actions], axis=0)
