"""Training configuration: every PPO, sampling, logging and checkpoint knob in one place.

The trainer's parameters are not scattered through the implementation.  They live in three
frozen dataclasses -- :class:`PPOConfig`, :class:`SamplingConfig` and :class:`EvalConfig` --
collected by :class:`TrainingConfig`, which is what :func:`load_training_config` builds from
a YAML file's ``training:`` block.

The file's ``instances:``/``shared:`` blocks are *not* re-parsed here: they are the
environment's own configuration and are read by
:func:`hk_rl_env.config.load_configs` exactly as before.  One file can therefore describe
both the environments and the training run that drives them::

    training:
      model: {use_terrain_encoder: false}
      ppo: {learning_rate: 0.0003, n_epochs: 4}
      sampling: {target_transitions: 2048}
      instance_roles: {hollow_knight_0: train, eval_0: eval}

    instances:
      - instance_id: hollow_knight_0
        mode: mock

:func:`load_boss_training_config` is the per-boss front door to the same machinery: it loads
``configs/bosses/<boss>/config.yaml`` (with the generated ``vocabulary.yaml`` merged into its
observation contract, and the optional ``reward.yaml`` merged into ``shared.reward``) rather
than a single file.  See ``docs/boss_configs.md``.

Coercion follows the environment's own configuration conventions (see
:mod:`hk_rl_env.config`): nested sections are built recursively, tuple fields accept YAML
lists, and an unknown key is a loud :class:`TrainingConfigError` rather than a silently
ignored setting.  :meth:`TrainingConfig.validate` is meant to run at startup, so an invalid
combination fails before any game or environment is touched.

The model's *observation contract* is deliberately not settable here.  ``training.model``
carries the architecture's own knobs (the encoder switches, ``entity_pooling``,
``attention_heads``, ``dropout``), and its observation contract is taken from the
environments the run drives, so
the model cannot be configured against a contract the environment does not emit.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from hk_rl_env.config import (
    ConfigError,
    EnvConfig,
    InstanceConfig,
    load_boss_document,
    load_configs,
)

# ``training/`` already requires PyTorch (``training/__init__`` imports the checkpoint layer,
# which imports the model), so reaching into ``model.config`` adds no new requirement.  Only
# ``model.config`` is used -- the architecture configuration is a dataclass and does not need
# torch itself.
from model.config import ModelConfig, ModelConfigError

__all__ = [
    "TrainingConfigError",
    "PPOConfig",
    "SamplingConfig",
    "EvalConfig",
    "TrainingConfig",
    "load_training_config",
    "load_boss_training_config",
    "TRAIN_ROLE",
    "EVAL_ROLE",
    "DEBUG_ROLE",
    "INSTANCE_ROLES",
]

#: Instance roles.  Only :data:`TRAIN_ROLE` instances contribute to the rollout buffer;
#: evaluation and debugging instances are driven for their metrics alone (or not at all).
TRAIN_ROLE = "train"
EVAL_ROLE = "eval"
DEBUG_ROLE = "debug"
INSTANCE_ROLES: tuple[str, ...] = (TRAIN_ROLE, EVAL_ROLE, DEBUG_ROLE)

#: Device selectors accepted for ``TrainingConfig.device``.  ``auto`` uses CUDA when it is
#: actually available and falls back to CPU; the others are explicit and are *rejected*
#: when unavailable, because quietly training on a different device than the one asked for
#: is the same class of silent substitution the rest of the project refuses.
DEVICE_CHOICES: tuple[str, ...] = ("auto", "cpu", "cuda")


class TrainingConfigError(ValueError):
    """Raised when a training configuration is invalid or contradicts the instances."""


@dataclass(frozen=True)
class PPOConfig:
    """The PPO hyper-parameters, all configurable.

    Defaults are the task's starting point (rollout target 2048, minibatch 256, 4 epochs)
    and conservative values for the rest.  Nothing here is hard-coded in the algorithm.
    """

    #: Optimiser step size.
    learning_rate: float = 3.0e-4
    #: Discount factor.
    gamma: float = 0.99
    #: GAE trace decay.
    gae_lambda: float = 0.95
    #: PPO policy clip coefficient (``eps`` in the clipped surrogate objective).
    clip_range: float = 0.2
    #: Optional value-function clipping coefficient.  ``None`` (the default) means the value
    #: loss is unclipped -- value clipping is off unless explicitly configured.
    clip_range_vf: float | None = None
    #: Weight on the critic loss.
    value_coefficient: float = 0.5
    #: Weight on the policy entropy bonus.
    entropy_coefficient: float = 0.01
    #: Maximum gradient norm for clipping.
    max_grad_norm: float = 0.5
    #: Number of passes over the rollout per update.
    n_epochs: int = 4
    #: Minibatch size drawn from the rollout (without shuffling bias: a new permutation
    #: every epoch, and the final short minibatch is used rather than dropped).
    minibatch_size: int = 256
    #: Decisions per recurrent sequence chunk.  Ignored when the model has no GRU.  Chunks
    #: never cross an episode boundary or a dropped-step gap; ``minibatch_size`` is a
    #: transition budget, so a chunk longer than it becomes a one-chunk minibatch.
    sequence_length: int = 32
    #: Approximate KL-divergence threshold.  ``None`` disables the check entirely.
    target_kl: float | None = 0.015
    #: When True, the epoch loop stops early once the mean approximate KL of a minibatch
    #: exceeds ``target_kl``.  Ignored when ``target_kl`` is None.
    early_stop_on_kl: bool = True
    #: Standardise advantages within each rollout (with a variance guard).
    normalize_advantages: bool = True
    #: Guard used by advantage normalisation, so a constant (zero-variance) advantage set
    #: cannot produce a division by zero.
    advantage_epsilon: float = 1.0e-8
    #: Bootstrap the critic from the next observation of a genuinely *truncated* transition
    #: (step limit, state timeout, replay exhaustion).  Genuine terminals never bootstrap,
    #: whatever this is set to.
    bootstrap_on_truncation: bool = True
    #: Also bootstrap the critic from ``V(next_obs)`` on a rollout-boundary row (the last
    #: non-terminal row of an environment when the rollout target is reached mid-episode).
    #: Off by default to preserve the legacy forced-reset contract; enable alongside
    #: ``sampling.preserve_episodes_across_rollouts`` so long multi-phase fights are not
    #: treated as zero-value deaths at every rollout boundary.
    bootstrap_on_boundary: bool = False
    #: Treat the ``noop`` slot (bit 8) as a conditional gate on the other eight buttons in
    #: the policy's log-probability and entropy.  When ``noop == 1``, the environment
    #: ignores the other eight bits; masking them stops PPO from injecting gradient noise
    #: and entropy pressure into unexecuted buttons.  Off by default for compatibility with
    #: independent-Bernoulli tests.
    mask_noop_distribution: bool = False
    #: Symmetric clamp applied to the actor logits before the Bernoulli distribution, so a
    #: saturated logit cannot turn a log-probability into ``inf``.
    logit_clamp: float = 20.0

    def validate(self) -> None:
        if self.learning_rate <= 0:
            raise TrainingConfigError("ppo.learning_rate must be > 0")
        if not (0.0 < self.gamma <= 1.0):
            raise TrainingConfigError("ppo.gamma must be in (0, 1]")
        if not (0.0 <= self.gae_lambda <= 1.0):
            raise TrainingConfigError("ppo.gae_lambda must be in [0, 1]")
        if not (0.0 < self.clip_range < 1.0):
            raise TrainingConfigError("ppo.clip_range must be in (0, 1)")
        if self.clip_range_vf is not None and not (0.0 < self.clip_range_vf < 1.0):
            raise TrainingConfigError("ppo.clip_range_vf must be in (0, 1) when set")
        if self.value_coefficient < 0:
            raise TrainingConfigError("ppo.value_coefficient must be >= 0")
        if self.entropy_coefficient < 0:
            raise TrainingConfigError("ppo.entropy_coefficient must be >= 0")
        if self.max_grad_norm <= 0:
            raise TrainingConfigError("ppo.max_grad_norm must be > 0")
        if self.n_epochs < 1:
            raise TrainingConfigError("ppo.n_epochs must be >= 1")
        if self.minibatch_size < 1:
            raise TrainingConfigError("ppo.minibatch_size must be >= 1")
        if self.sequence_length < 1:
            raise TrainingConfigError("ppo.sequence_length must be >= 1")
        if self.target_kl is not None and self.target_kl <= 0:
            raise TrainingConfigError("ppo.target_kl must be > 0 when set")
        if self.advantage_epsilon <= 0:
            raise TrainingConfigError("ppo.advantage_epsilon must be > 0")
        if self.logit_clamp <= 0:
            raise TrainingConfigError("ppo.logit_clamp must be > 0")
        if not isinstance(self.bootstrap_on_boundary, bool):
            raise TrainingConfigError("ppo.bootstrap_on_boundary must be a bool")
        if not isinstance(self.mask_noop_distribution, bool):
            raise TrainingConfigError("ppo.mask_noop_distribution must be a bool")


@dataclass(frozen=True)
class SamplingConfig:
    """How a rollout is collected: the global transition target and worker health."""

    #: The **global** accepted-transition target for one rollout.  Collection stops
    #: dispatching once this many *valid* transitions have been accepted; a rollout is never
    #: extended until every episode finishes, and overshoot from in-flight actions is kept.
    target_transitions: int = 2048
    #: Collector threads.  ``None`` means one per training instance; ``1`` runs the workers
    #: sequentially, which is fully deterministic and is what the offline tests use.
    max_workers: int | None = None
    #: Wall-clock budget for one rollout.  When it expires, dispatch stops and the rollout is
    #: finalised with whatever was accepted -- so one stalled instance can never hold the
    #: whole training loop up forever.
    collection_timeout_s: float = 300.0
    #: Per-instance cap on attempted steps within one rollout.  This bounds the case where an
    #: instance produces only rejected/stale steps and therefore never advances the accepted
    #: count.
    max_steps_per_instance: int = 20_000
    #: Drop a step whose observation was not fresh (``info['observation_is_new'] is False``).
    #: Such a step did not advance the state, so it is not a state transition; an action
    #: request, an acknowledgement or a repeated state update never becomes a transition on
    #: its own.  Turning this off records stale steps as transitions instead.
    drop_stale_transitions: bool = True
    #: Also drop a step whose command was rejected or timed out.  Off by default: the state
    #: advanced and the reward manager has already charged ``action_failure_penalty``, so the
    #: step is a real transition -- only the *acknowledgement* is not.
    drop_failed_actions: bool = False
    #: Batch policy inference across ready workers on one background thread.  Off by default;
    #: live templates enable it.  The collector falls back to per-worker ``act`` when the
    #: policy has no ``act_batch`` or when ``max_workers == 1``.
    batch_inference: bool = False
    #: Maximum rows per batched forward.  ``None`` drains every ready request (at most the
    #: active worker count); an integer caps it.
    inference_batch_size: int | None = None
    #: How long the first request waits for other ready workers before the batch is forwarded.
    inference_gather_ms: float = 2.0
    #: Drive every training instance from **one thread at a fixed wall-clock tick**
    #: instead of one worker thread per instance (the tick experiment's loop,
    #: ``training/tickloop.py``).  Each tick reads every instance's newest frame without
    #: blocking, runs one forward for every instance that is ready to decide, submits the
    #: actions and drains the acks once for the batch, so inference never sits inside an
    #: instance's decision cycle.  ``max_workers``/``batch_inference`` do not apply in this
    #: mode.  Off by default: the worker path is the tested default.
    tick_mode: bool = False
    #: Ticks per second for ``tick_mode``.  ``None`` derives it from the instances' own
    #: ``episode.decisions_per_second * episode.game_speed`` (the wall-clock decision rate
    #: the pacing config already implies).  Offline (mock/replay) instances run the loop
    #: without sleeping, because their frames are produced on demand rather than by a clock.
    tick_hz: float | None = None
    #: A worker's request budget.  A timeout is cancellation, not a policy failure.
    inference_timeout_s: float = 10.0
    #: Keep unfinished episodes alive across rollout boundaries instead of forcing a fight
    #: reset after every rollout.  When True, each instance left mid-fight carries its
    #: episode accumulators and recurrent hidden state into the next rollout; pair with
    #: ``ppo.bootstrap_on_boundary: true`` for unbiased GAE at the rollout cut.  Off by
    #: default to keep existing forced-reset semantics unchanged.
    preserve_episodes_across_rollouts: bool = False

    def validate(self) -> None:
        if self.target_transitions < 1:
            raise TrainingConfigError("sampling.target_transitions must be >= 1")
        if self.max_workers is not None and self.max_workers < 1:
            raise TrainingConfigError("sampling.max_workers must be >= 1 or null")
        if self.collection_timeout_s <= 0:
            raise TrainingConfigError("sampling.collection_timeout_s must be > 0")
        if self.max_steps_per_instance < 1:
            raise TrainingConfigError("sampling.max_steps_per_instance must be >= 1")
        if not isinstance(self.batch_inference, bool):
            raise TrainingConfigError("sampling.batch_inference must be a bool")
        if self.inference_batch_size is not None:
            if isinstance(self.inference_batch_size, bool) or not isinstance(
                self.inference_batch_size, int
            ):
                raise TrainingConfigError(
                    "sampling.inference_batch_size must be an int or null"
                )
            if self.inference_batch_size < 1:
                raise TrainingConfigError(
                    "sampling.inference_batch_size must be >= 1 or null"
                )
        if self.inference_gather_ms < 0:
            raise TrainingConfigError("sampling.inference_gather_ms must be >= 0")
        if self.inference_timeout_s <= 0:
            raise TrainingConfigError("sampling.inference_timeout_s must be > 0")
        if not isinstance(self.tick_mode, bool):
            raise TrainingConfigError("sampling.tick_mode must be a bool")
        if not isinstance(self.preserve_episodes_across_rollouts, bool):
            raise TrainingConfigError(
                "sampling.preserve_episodes_across_rollouts must be a bool"
            )
        if self.tick_hz is not None:
            if isinstance(self.tick_hz, bool) or not isinstance(self.tick_hz, (int, float)):
                raise TrainingConfigError("sampling.tick_hz must be a number or null")
            if self.tick_hz <= 0:
                raise TrainingConfigError("sampling.tick_hz must be > 0 or null")


@dataclass(frozen=True)
class EvalConfig:
    """Optional evaluation instances.

    Evaluation is off by default and only does anything when at least one instance carries
    the ``eval`` role.  Eval instances are driven with the deterministic policy for their
    metrics alone -- they never contribute to the training rollout buffer.  They run either in
    bounded passes (the default) or, with ``continuous``, as an always-on fight loop.
    """

    enabled: bool = False
    #: Pass mode: run one evaluation pass every this many applied PPO updates (default 10).
    #: Continuous mode: log the fight counters every this many updates -- it never stops
    #: fighting, so this only sets the reporting window.
    interval_updates: int = 10
    #: Decisions per eval pass (pass mode only; a continuous runner has no pass budget).
    steps: int = 200
    #: Use the deterministic (argmax) action rather than a sample.
    deterministic: bool = True
    #: Keep the eval instances running continuously -- the deterministic policy, one fight
    #: after another, reset on the same terminal conditions a training instance uses -- rather
    #: than driving them in a bounded pass every ``interval_updates`` updates.  Continuous eval
    #: is independent of the update: the window it drives is never reset or paused by training.
    #: ``interval_updates`` then controls how often its counters are logged, not when it fights.
    continuous: bool = False
    #: Device for the continuous eval runner's private model copy.  ``None`` means "CPU when
    #: training is CUDA, otherwise the training device", so a GPU training batcher is not
    #: contended by a second CUDA stream from the monitoring window.  Pass-based eval uses
    #: the trainer's live policy and ignores this.
    device: str | None = None
    #: Which logged metric decides the ``best`` checkpoint; higher is better.  The default is
    #: the dense signal (boss HP removed) rather than the rare, binary boss-defeat count --
    #: training episode reward is deliberately *not* used.
    best_metric: str = "eval/boss_hp_decrease"
    #: Keep a ``best`` checkpoint alongside the latest one.  Requires an evaluation metric,
    #: which in turn requires an eval instance.
    save_best: bool = False

    def validate(self) -> None:
        if self.interval_updates < 1:
            raise TrainingConfigError("eval.interval_updates must be >= 1")
        if self.steps < 1 and not self.continuous:
            raise TrainingConfigError("eval.steps must be >= 1 (pass-based evaluation)")
        if not self.best_metric:
            raise TrainingConfigError("eval.best_metric must not be empty")
        if self.device is not None and self.device not in DEVICE_CHOICES:
            raise TrainingConfigError(
                f"eval.device must be one of {DEVICE_CHOICES} or null, got {self.device!r}"
            )


@dataclass(frozen=True)
class TrainingConfig:
    """One training run's configuration."""

    seed: int | None = None
    #: ``auto`` | ``cpu`` | ``cuda``.
    device: str = "auto"
    #: Optional ``torch.set_num_threads`` value.  ``None`` leaves torch's default.  Only
    #: meaningful for CPU inference/update; the GPU batched path ignores it.
    torch_threads: int | None = None
    #: Rollouts (and therefore PPO updates) to run in total.
    total_rollouts: int = 200
    checkpoint_dir: str = "runs/checkpoints"
    #: Save a checkpoint every this many rollouts.  ``0`` disables periodic saving.
    checkpoint_interval: int = 10
    #: Delete all but this many numbered checkpoints.  ``None`` keeps everything.
    keep_last_checkpoints: int | None = 5
    #: Write a metrics record every this many rollouts.
    log_interval: int = 1
    #: JSONL metrics file.  ``None`` keeps metrics in memory only.
    metrics_path: str | None = None
    #: TensorBoard log directory.  ``None`` (the default) disables TensorBoard entirely, so
    #: a run never needs the package unless it asks for it.  The same records that reach the
    #: JSONL file are written here as scalars, plus one scalar per finished fight
    #: (``fight/win`` and ``fight/boss_hp_decrease``) stepped by fight ordinal.
    tensorboard_dir: str | None = None
    #: Suspend the training game processes while the PPO update (and its metrics, checkpoint
    #: and eval bookkeeping) runs, so the fight does not advance between rollouts.  The next
    #: rollout resumes them before its first reset.  No-op unless ``freeze_registry`` names
    #: live pids; mock and replay runs leave it unset.
    freeze_during_update: bool = True
    #: Path to the live launcher's ``instances.json`` (instance id -> pid).  The launcher
    #: points this at the run's own registry; ``None`` means there is nothing to freeze.
    freeze_registry: str | None = None
    #: Instance id -> role (``train`` | ``eval`` | ``debug``).  An instance not listed here
    #: is a training instance.
    instance_roles: Mapping[str, str] = field(default_factory=dict)

    #: The network's architecture and its own knobs (the encoder switches,
    #: ``entity_pooling``, ``attention_heads``, ``dropout``).  ``None`` means "derive it from the instances'
    #: observation contract", which is what a caller building a
    #: :class:`TrainingConfig` in Python gets; the YAML loader always fills this in, so a
    #: loaded configuration names its architecture explicitly.
    model: ModelConfig | None = None

    ppo: PPOConfig = field(default_factory=PPOConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def validate(self) -> None:
        if self.device not in DEVICE_CHOICES:
            raise TrainingConfigError(
                f"device must be one of {DEVICE_CHOICES}, got {self.device!r}"
            )
        if self.torch_threads is not None:
            if isinstance(self.torch_threads, bool) or not isinstance(
                self.torch_threads, int
            ):
                raise TrainingConfigError("torch_threads must be an int or null")
            if self.torch_threads < 1:
                raise TrainingConfigError("torch_threads must be >= 1 or null")
        if self.total_rollouts < 1:
            raise TrainingConfigError("total_rollouts must be >= 1")
        if self.checkpoint_interval < 0:
            raise TrainingConfigError("checkpoint_interval must be >= 0")
        if self.keep_last_checkpoints is not None and self.keep_last_checkpoints < 1:
            raise TrainingConfigError("keep_last_checkpoints must be >= 1 or null")
        if self.log_interval < 1:
            raise TrainingConfigError("log_interval must be >= 1")
        if not self.checkpoint_dir:
            raise TrainingConfigError("checkpoint_dir must not be empty")
        if self.tensorboard_dir is not None and not str(self.tensorboard_dir).strip():
            raise TrainingConfigError("tensorboard_dir must be a path or null")
        if self.freeze_registry is not None and not str(self.freeze_registry).strip():
            raise TrainingConfigError("freeze_registry must be a path or null")
        for instance_id, role in self.instance_roles.items():
            if role not in INSTANCE_ROLES:
                raise TrainingConfigError(
                    f"instance_roles[{instance_id!r}] must be one of {INSTANCE_ROLES}, "
                    f"got {role!r}"
                )
        self.ppo.validate()
        self.sampling.validate()
        self.eval.validate()
        if self.ppo.minibatch_size > self.sampling.target_transitions:
            raise TrainingConfigError(
                f"ppo.minibatch_size ({self.ppo.minibatch_size}) exceeds "
                f"sampling.target_transitions ({self.sampling.target_transitions}); no "
                "minibatch could ever be drawn"
            )

    def validate_against(self, instances: InstanceConfig) -> None:
        """Reject a configuration that contradicts the instance set it will drive.

        Called by :func:`load_training_config`, so the combination is checked once at
        startup: an unknown instance id in ``instance_roles``, no training instance at all,
        or an enabled evaluation with nothing to evaluate are all errors rather than
        surprises halfway through a run.
        """
        self.validate()
        instances.validate()
        known = {cfg.instance_id for cfg in instances.instances}
        unknown = sorted(set(self.instance_roles) - known)
        if unknown:
            raise TrainingConfigError(
                f"instance_roles names unknown instance(s) {unknown}; configured instances "
                f"are {sorted(known)}"
            )
        if not self.train_instance_ids(instances):
            raise TrainingConfigError(
                "no training instance: every configured instance has an eval or debug role, "
                "so no rollout could ever be collected"
            )
        if self.eval.enabled and not self.eval_instance_ids(instances):
            raise TrainingConfigError(
                "eval.enabled is set but no instance has the 'eval' role; either mark one "
                "with instance_roles or turn evaluation off"
            )
        if self.eval.save_best and not self.eval.enabled:
            raise TrainingConfigError("eval.save_best requires eval.enabled")

    # ------------------------------------------------------------------ roles
    def role_of(self, instance_id: str) -> str:
        """The role of one instance; unlisted instances are training instances."""
        return self.instance_roles.get(instance_id, TRAIN_ROLE)

    def instance_ids_with_role(self, instances: InstanceConfig, role: str) -> tuple[str, ...]:
        return tuple(
            cfg.instance_id for cfg in instances.instances if self.role_of(cfg.instance_id) == role
        )

    def train_instance_ids(self, instances: InstanceConfig) -> tuple[str, ...]:
        """The instances whose transitions may enter the rollout buffer."""
        return self.instance_ids_with_role(instances, TRAIN_ROLE)

    def eval_instance_ids(self, instances: InstanceConfig) -> tuple[str, ...]:
        return self.instance_ids_with_role(instances, EVAL_ROLE)

    def debug_instance_ids(self, instances: InstanceConfig) -> tuple[str, ...]:
        return self.instance_ids_with_role(instances, DEBUG_ROLE)

    # -------------------------------------------------------------------- model
    def resolve_model_config(self, train_configs: Sequence[EnvConfig]) -> ModelConfig:
        """The architecture to build: the configured one, or one derived from the contract.

        ``train_configs`` are the instances that will actually be driven (role ``train``), in
        order.  A configured architecture whose observation contract disagrees with theirs is
        an error rather than a surprise at the first checkpoint: the two would produce
        different observation schemas, and the model would reject every real frame.
        """
        if not train_configs:
            raise TrainingConfigError("no training instances to derive a model from")
        contract = train_configs[0].observation
        if self.model is None:
            return ModelConfig(observation=contract)
        if self.model.observation != contract:
            raise TrainingConfigError(
                "the configured model's observation contract does not match the training "
                "instances': the model and the environment would disagree about vocabulary "
                "sizes and feature widths.  Build the model with "
                "ModelConfig(observation=<the instances' contract>) or leave "
                "training.model's observation unset."
            )
        return self.model

    # ------------------------------------------------------------------ output
    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe view, stored in every checkpoint."""
        return _clean(dataclasses.asdict(self))

    def as_dict(self) -> dict[str, Any]:  # pragma: no cover - alias, for symmetry
        return self.to_dict()


# --------------------------------------------------------------------------- loading

#: Nested sections, by field name on :class:`TrainingConfig`.
SECTION_TYPES: dict[str, type] = {
    "ppo": PPOConfig,
    "sampling": SamplingConfig,
    "eval": EvalConfig,
}


def _clean(value: Any) -> Any:
    """Recursively convert tuples/mappings into JSON-serialisable structures."""
    if isinstance(value, (tuple, list)):
        return [_clean(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _clean(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _coerce(cfg_cls: type, data: Mapping[str, Any] | None, path: str) -> Any:
    """Build a frozen dataclass from a mapping, rejecting unknown keys.

    Nested sections are built recursively, so a YAML file can set any field at any depth.
    """
    if data is None:
        return cfg_cls()
    if not isinstance(data, Mapping):
        raise TrainingConfigError(f"{path} must be a mapping, got {type(data).__name__}")
    known = {f.name for f in dataclasses.fields(cfg_cls)}
    unknown = set(data) - known
    if unknown:
        raise TrainingConfigError(f"{path}: unknown key(s) {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        section = SECTION_TYPES.get(key)
        if section is not None:
            kwargs[key] = _coerce(section, value, f"{path}.{key}")
        elif key == "instance_roles":
            if not isinstance(value, Mapping):
                raise TrainingConfigError(f"{path}.instance_roles must be a mapping")
            kwargs[key] = {str(k): str(v) for k, v in value.items()}
        else:
            kwargs[key] = value
    return cfg_cls(**kwargs)


def _model_from_block(
    block: Any, observation: Any, path: str
) -> ModelConfig:
    """Build the model configuration from a ``training.model`` block.

    ``observation`` is injected from the environments rather than read from the block, so the
    model and the environment cannot be configured against different contracts.
    """
    if not isinstance(block, Mapping):
        raise TrainingConfigError(f"{path} must be a mapping, got {type(block).__name__}")
    if "observation" in block:
        raise TrainingConfigError(
            f"{path}.observation is not settable here: the model's observation contract is "
            "the environments' own (shared.observation), so configuring it a second time "
            "would let the two drift apart.  Remove it."
        )
    try:
        return ModelConfig.from_dict({**block, "observation": dataclasses.asdict(observation)})
    except ModelConfigError as exc:
        raise TrainingConfigError(f"{path}: {exc}") from exc


def _read_document(path: str | Path) -> Mapping[str, Any]:
    """Read one YAML file that must be a mapping (local ``yaml`` import, as in hk_rl_env)."""
    import yaml  # local import: PyYAML is only needed for file-based configuration

    path = Path(path)
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def training_from_document(
    document: Mapping[str, Any],
    source: Any,
) -> tuple[InstanceConfig, TrainingConfig]:
    """Build the instance half and the training half of one configuration document.

    The instance half goes through the environment's own :func:`hk_rl_env.config.load_configs`
    unchanged, so a boss folder is nothing more than an ordinary instance configuration with
    extra sections.  The two halves are then checked against each other.
    """
    instances = load_configs(document)
    raw_training = document.get("training")
    if raw_training is None:
        raise TrainingConfigError(
            f"{source}: no 'training:' section; a training run needs its PPO and sampling "
            "settings (see configs/train_mock.yaml)"
        )
    if not isinstance(raw_training, Mapping):
        raise TrainingConfigError(f"{source}: 'training' must be a mapping")

    # ``model`` is popped before the generic coercion: it needs the instances' observation
    # contract, so it is built here rather than by ``_coerce``.
    raw = dict(raw_training)
    raw_model = raw.pop("model", None)
    config = _coerce(TrainingConfig, raw, "training")
    config.validate_against(instances)

    train_ids = set(config.train_instance_ids(instances))
    contract = next(c.observation for c in instances.instances if c.instance_id in train_ids)
    model = (
        ModelConfig(observation=contract)
        if raw_model is None
        else _model_from_block(raw_model, contract, "training.model")
    )
    return instances, dataclasses.replace(config, model=model)


def load_training_config(
    path: str | Path,
) -> tuple[InstanceConfig, TrainingConfig]:
    """Load one YAML file's ``instances:`` block and its ``training:`` block.

    The instance half is the environment's own configuration and is built by
    :func:`hk_rl_env.config.load_configs`, unchanged.  The two are then checked against
    each other, so role names that do not exist are a startup error.
    """
    return training_from_document(_read_document(path), path)


def load_boss_training_config(
    name: str,
    *,
    root: str | Path | None = None,
) -> tuple[InstanceConfig, TrainingConfig]:
    """Load a training run from one boss folder.

    ``root/<name>/config.yaml`` supplies the instances, the model architecture and every
    training knob; the generated ``root/<name>/vocabulary.yaml`` is merged into the
    observation contract.  This is what ``--boss`` on the training CLI calls.
    """
    document, config_path = load_boss_document(name, root=root)
    return training_from_document(document, config_path)
