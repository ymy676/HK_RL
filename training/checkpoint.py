"""Training checkpoints: model, optimiser, counters and RNG, in one atomic file.

The container is the project's existing framework-free checkpoint
(:func:`hk_rl_env.rl.checkpoint.save_checkpoint`) -- named numpy arrays plus JSON-safe
metadata, written atomically through a temp file and ``os.replace``, so an interrupted save
never damages the previous valid checkpoint.  No pickled objects travel in it; the optimiser
state is decomposed into arrays and plain scalars and rebuilt through PyTorch's own
``load_state_dict``.

What one file carries:

* ``model/<parameter>`` -- the whole actor-critic ``state_dict``;
* ``optimizer/state/<index>/<field>`` plus the scalar parts of the optimiser state;
* counters: rollout index, policy version, applied PPO updates, total transitions seen;
* the model's compatibility block (config, ``num_actions``, architecture fingerprint, FSM
  vocabulary and fingerprint, observation-schema fingerprint), exactly the metadata
  :mod:`model.checkpoint` writes, so a checkpoint taken here can still be rejected on
  mismatch;
* the training configuration, the instance summary and the RNG states.

Loading checks every fingerprint **before** it touches a weight, and then loads with
``strict=True``: a model whose encoder switches, FSM vocabulary, action count or observation
contract differ is refused with a message naming the difference, never partially filled.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from hk_rl_env.config import InstanceConfig
from hk_rl_env.rl.checkpoint import (
    Checkpoint,
    CheckpointError,
    CheckpointManager,
    load_checkpoint,
    save_checkpoint,
)
from model.actor_critic import HollowKnightActorCritic
from model.checkpoint import (
    MODEL_CHECKPOINT_FORMAT_VERSION,
    architecture_fingerprint,
    identity_config,
    observation_schema_record,
)
from model.config import ModelConfig
from model.vocabularies import FSM_VOCABULARY_SOURCE, fsm_fingerprint

from .config import TrainingConfig

__all__ = [
    "TRAINING_CHECKPOINT_FORMAT_VERSION",
    "TrainingCheckpointError",
    "LoadedTrainingCheckpoint",
    "save_training_checkpoint",
    "load_training_checkpoint",
    "training_checkpoint_manager",
    "CheckpointManager",
]

#: Bumped whenever this checkpoint's layout or required metadata changes.
#: Version 2 carries the recurrent model configuration; version 3 carries the 512-wide
#: PPO-facing vector and the ``charge_norm`` observation column.
TRAINING_CHECKPOINT_FORMAT_VERSION = 3


class TrainingCheckpointError(RuntimeError):
    """Raised when a training checkpoint cannot be written, read or safely matched."""


@dataclass
class LoadedTrainingCheckpoint:
    """A restored training state: the model, its metadata and the counters to resume from."""

    model: HollowKnightActorCritic
    checkpoint: Checkpoint
    meta: dict[str, Any]
    rollout_index: int
    policy_version: int
    updates_applied: int
    total_transitions: int
    best_metric: float | None

    @property
    def step(self) -> int:
        return int(self.checkpoint.step)


# ----------------------------------------------------------------------------- helpers


def _clean(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_clean(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _clean(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _instance_summary(instances: InstanceConfig | None) -> list[dict[str, Any]]:
    """A compact, JSON-safe description of the instances a run was driving."""
    if instances is None:
        return []
    return [
        {
            "instance_id": config.instance_id,
            "mode": config.mode.value,
            "seed": config.seed,
            "action_transport": config.action_transport,
            "state_source_path": config.state_source_path,
        }
        for config in instances.instances
    ]


def _numpy_rng_state(rng: np.random.Generator | None) -> dict[str, Any] | None:
    """A JSON-safe snapshot of a numpy ``Generator``'s bit generator state."""
    if rng is None:
        return None
    state = rng.bit_generator.state
    return json.loads(json.dumps(state, default=str))


def _flatten_optimizer(optimizer: torch.optim.Optimizer) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Split an optimiser state into named arrays and JSON-safe metadata.

    Uses the optimiser's own ``state_dict()`` rather than its internals: that is the
    documented, version-stable shape (``{"state": {param index: {...}}, "param_groups":
    [...]}``), and different torch releases key ``param_groups['params']`` differently --
    indices in one, the parameter objects themselves in another.  Tensor entries become
    arrays (``optimizer/state/<index>/<key>``); anything else goes into the metadata.
    """
    state_dict = optimizer.state_dict()
    arrays: dict[str, np.ndarray] = {}
    scalar_state: dict[str, Any] = {}
    for index, state in (state_dict.get("state") or {}).items():
        for key, value in state.items():
            name = f"optimizer/state/{index}/{key}"
            if torch.is_tensor(value):
                arrays[name] = value.detach().cpu().numpy()
            else:
                scalar_state[f"{index}/{key}"] = value

    param_groups: list[dict[str, Any]] = []
    group_params: list[list[int]] = []
    for group in state_dict.get("param_groups") or []:
        param_groups.append(
            _clean({key: value for key, value in group.items() if key != "params"})
        )
        group_params.append([int(index) for index in group.get("params", [])])

    meta = {
        "optimizer/scalars": scalar_state,
        "optimizer/param_groups": param_groups,
        "optimizer/param_indices": group_params,
    }
    return arrays, meta


def _rebuild_optimizer_state(
    checkpoint: Checkpoint, optimizer: torch.optim.Optimizer
) -> None:
    """Restore ``optimizer`` from the arrays and scalars a checkpoint carries."""
    meta = checkpoint.meta
    scalars = dict(meta.get("optimizer/scalars") or {})
    groups = meta.get("optimizer/param_groups")
    indices = meta.get("optimizer/param_indices")
    if not groups or indices is None:
        raise TrainingCheckpointError(
            "the checkpoint carries no optimiser state; it cannot be used to resume training"
        )

    state: dict[int, dict[str, Any]] = {}
    prefix = "optimizer/state/"
    for name, array in checkpoint.arrays.items():
        if not name.startswith(prefix):
            continue
        index_text, _, field = name[len(prefix) :].partition("/")
        state.setdefault(int(index_text), {})[field] = torch.as_tensor(array)
    for key, value in scalars.items():
        index_text, _, field = key.partition("/")
        state.setdefault(int(index_text), {})[field] = value

    rebuilt = {
        "state": state,
        "param_groups": [
            {**group, "params": [int(i) for i in group_indices]}
            for group, group_indices in zip(groups, indices, strict=True)
        ],
    }
    try:
        optimizer.load_state_dict(rebuilt)
    except (ValueError, KeyError) as exc:
        raise TrainingCheckpointError(
            f"the optimiser state in the checkpoint does not fit this optimiser: {exc}"
        ) from exc


# ------------------------------------------------------------------------------- save


def save_training_checkpoint(
    path: str | Path,
    *,
    model: HollowKnightActorCritic,
    optimizer: torch.optim.Optimizer,
    training_config: TrainingConfig,
    rollout_index: int,
    policy_version: int,
    updates_applied: int = 0,
    total_transitions: int = 0,
    instances: InstanceConfig | None = None,
    metrics: Mapping[str, float] | None = None,
    numpy_rng: np.random.Generator | None = None,
    torch_rng: torch.Tensor | None = None,
    best_metric: float | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Write one complete training checkpoint atomically."""
    config = model.config
    meta: dict[str, Any] = {
        "training_format": TRAINING_CHECKPOINT_FORMAT_VERSION,
        # The model's own block, so the same compatibility checks apply here.
        "model_format": MODEL_CHECKPOINT_FORMAT_VERSION,
        "config": config.to_dict(),
        "num_actions": int(model.num_actions),
        "architecture_fingerprint": architecture_fingerprint(config, model.num_actions),
        "fsm_vocabulary": list(model.fsm_vocabulary),
        "fsm_vocabulary_source": FSM_VOCABULARY_SOURCE,
        "fsm_fingerprint": fsm_fingerprint(model.fsm_vocabulary),
        "observation_schema": observation_schema_record(config.observation),
        "torch_version": torch.__version__,
        # The training state.
        "training_config": training_config.to_dict(),
        "instances": _instance_summary(instances),
        "rollout_index": int(rollout_index),
        "policy_version": int(policy_version),
        "updates_applied": int(updates_applied),
        "total_transitions": int(total_transitions),
        "best_metric": None if best_metric is None else float(best_metric),
        "metrics": {k: float(v) for k, v in (metrics or {}).items()},
        "numpy_rng_state": _numpy_rng_state(numpy_rng),
    }
    if extra_meta:
        meta = {**dict(extra_meta), **meta}

    arrays: dict[str, np.ndarray] = {}
    for name, tensor in model.state_dict().items():
        if not isinstance(tensor, torch.Tensor):
            raise TrainingCheckpointError(
                f"state_dict entry {name!r} is {type(tensor).__name__}, not a tensor; the "
                "checkpoint container stores arrays only"
            )
        arrays[f"model/{name}"] = tensor.detach().cpu().numpy()
    optimizer_arrays, optimizer_meta = _flatten_optimizer(optimizer)
    arrays.update(optimizer_arrays)
    meta.update(optimizer_meta)
    if torch_rng is not None:
        arrays["rng/torch"] = torch_rng.cpu().numpy()

    try:
        return save_checkpoint(path, step=int(rollout_index), arrays=arrays, meta=meta)
    except CheckpointError as exc:  # pragma: no cover - defensive
        raise TrainingCheckpointError(f"could not write training checkpoint: {exc}") from exc


# ------------------------------------------------------------------------------- load


def load_training_checkpoint(
    path: str | Path,
    *,
    model: HollowKnightActorCritic | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str | None = None,
    restore_torch_rng: bool = True,
) -> LoadedTrainingCheckpoint:
    """Restore a checkpoint, or refuse it and say why.

    When ``model`` is given, its encoder switches, FSM vocabulary, action count and
    observation contract are compared against the checkpoint's before any weight is read, and
    the tensors are then loaded with ``strict=True``.  When it is not, the model is rebuilt
    from the checkpoint's own configuration, so it always matches.
    """
    try:
        checkpoint = load_checkpoint(path)
    except CheckpointError as exc:
        raise TrainingCheckpointError(str(exc)) from exc

    meta = dict(checkpoint.meta)
    if meta.get("training_format") != TRAINING_CHECKPOINT_FORMAT_VERSION:
        raise TrainingCheckpointError(
            f"{path} is not a training checkpoint (training format "
            f"{meta.get('training_format')!r}; this build writes "
            f"{TRAINING_CHECKPOINT_FORMAT_VERSION})"
        )
    if meta.get("model_format") != MODEL_CHECKPOINT_FORMAT_VERSION:
        raise TrainingCheckpointError(
            f"{path} carries model format {meta.get('model_format')!r}; this build reads "
            f"{MODEL_CHECKPOINT_FORMAT_VERSION}"
        )
    try:
        config = ModelConfig.from_dict(meta["config"])
        num_actions = int(meta["num_actions"])
    except (KeyError, TypeError, ValueError) as exc:
        raise TrainingCheckpointError(
            f"{path} is missing usable model metadata ({exc})"
        ) from exc

    if meta.get("architecture_fingerprint") != architecture_fingerprint(config, num_actions):
        raise TrainingCheckpointError(
            f"{path}: stored architecture fingerprint does not match its own configuration "
            "(the file is inconsistent or was hand-edited)"
        )

    weights = {
        name[len("model/") :]: torch.as_tensor(array)
        for name, array in checkpoint.arrays.items()
        if name.startswith("model/")
    }
    if not weights:
        raise TrainingCheckpointError(f"{path} carries no model weights")

    if model is None:
        model = HollowKnightActorCritic(config, num_actions=num_actions)
    else:
        _verify_compatibility(model, meta, path)

    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise TrainingCheckpointError(
            f"{path}: weights do not fit the architecture: {exc}"
        ) from exc
    if device is not None:
        model.to(device)

    if optimizer is not None:
        _rebuild_optimizer_state(checkpoint, optimizer)

    if restore_torch_rng and "rng/torch" in checkpoint.arrays:
        torch.set_rng_state(
            torch.as_tensor(checkpoint.arrays["rng/torch"], dtype=torch.uint8).cpu()
        )

    best = meta.get("best_metric")
    return LoadedTrainingCheckpoint(
        model=model,
        checkpoint=checkpoint,
        meta=meta,
        rollout_index=int(meta.get("rollout_index", checkpoint.step)),
        policy_version=int(meta.get("policy_version", 0)),
        updates_applied=int(meta.get("updates_applied", 0)),
        total_transitions=int(meta.get("total_transitions", 0)),
        best_metric=None if best is None else float(best),
    )


def _verify_compatibility(
    model: HollowKnightActorCritic, meta: Mapping[str, Any], path: str | Path
) -> None:
    """Reject a checkpoint whose identity differs from ``model``'s, naming the difference."""
    config = model.config
    if identity_config(meta.get("config") or {}) != identity_config(config):
        raise TrainingCheckpointError(
            f"{path}: checkpoint configuration does not match this model "
            "(a different encoder switch, entity pooling, attention head count or "
            "observation contract)"
        )
    if meta.get("num_actions") != int(model.num_actions):
        raise TrainingCheckpointError(
            f"{path}: checkpoint num_actions {meta.get('num_actions')!r} does not match the "
            f"model's {int(model.num_actions)!r}"
        )
    if meta.get("fsm_fingerprint") != fsm_fingerprint(model.fsm_vocabulary):
        raise TrainingCheckpointError(
            f"{path}: checkpoint FSM vocabulary {meta.get('fsm_vocabulary')!r} does not "
            f"match the model's {list(model.fsm_vocabulary)!r} "
            f"(source: {FSM_VOCABULARY_SOURCE})"
        )
    stored_schema = (meta.get("observation_schema") or {}).get("fingerprint")
    if stored_schema != observation_schema_record(config.observation)["fingerprint"]:
        raise TrainingCheckpointError(
            f"{path}: checkpoint observation schema does not match this model's contract; "
            "the observation contract changed since the checkpoint was written"
        )
    if meta.get("architecture_fingerprint") != architecture_fingerprint(
        config, model.num_actions
    ):
        raise TrainingCheckpointError(
            f"{path}: stored architecture fingerprint does not match this model"
        )


def training_checkpoint_manager(
    directory: str | Path, *, keep_last: int | None = None, prefix: str = "ckpt"
) -> CheckpointManager:
    """The numbered-checkpoint manager this module writes through.

    ``latest`` is always written; the manager prunes everything beyond ``keep_last`` after
    each save.  A ``best`` checkpoint, when evaluation produces one, is a separate file the
    trainer names explicitly -- it is not part of the rotation.
    """
    return CheckpointManager(directory, prefix=prefix, keep_last=keep_last)
