"""Model checkpoint save and restore, with explicit compatibility rejection.

A model checkpoint is the PyTorch ``state_dict`` (as arrays, not a pickled object) plus the
metadata needed to know whether those weights belong to *this* architecture:

* the complete :class:`~model.config.ModelConfig`, including the optional-encoder
  switches, the boss-representation switch, the entity pooling mode and the whole
  observation contract;
* ``num_actions``;
* the boss FSM vocabulary **and** its fingerprint;
* an observation-schema fingerprint (the environment carries no explicit schema version
  string, so a stable hash of the contract's machine-readable description stands in for
  one);
* a single architecture fingerprint over all of the above.

Loading never does a permissive partial load.  :func:`load_model_state` compares every
fingerprint against the model it is asked to fill and raises
:class:`ModelCheckpointError` naming the difference -- switching an encoder on or off,
changing how the entity encoder pools, changing the FSM vocabulary or changing the action
count are all rejected, and the weights are then loaded with ``strict=True`` so a missing or
unexpected parameter is an error too.

The file format itself is the project's existing framework-free checkpoint container
(:func:`hk_rl_env.rl.checkpoint.save_checkpoint`): named numpy arrays plus JSON-safe
metadata, written atomically.

``entity_pooling`` postdates the first checkpoints.  Those files carry no such key, and the
attention pooler is the architecture they were trained with -- identical modules, identical
parameter names -- so :func:`identity_config` treats an absent key and ``"attention"`` as the
same identity.  An MLP-pooled checkpoint remains a different model and is refused against an
attention one, as the ``state_dict`` itself would also make plain.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from hk_rl_env.config import ObservationConfig
from hk_rl_env.observation.spec import make_spec
from hk_rl_env.rl.checkpoint import CheckpointError, load_checkpoint, save_checkpoint

from .actor_critic import HollowKnightActorCritic
from .config import ENTITY_POOLING_ATTENTION, ModelConfig
from .vocabularies import FSM_VOCABULARY_SOURCE, fsm_fingerprint

__all__ = [
    "MODEL_CHECKPOINT_FORMAT_VERSION",
    "ModelCheckpointError",
    "LoadedModelCheckpoint",
    "architecture_fingerprint",
    "identity_config",
    "observation_schema_record",
    "save_model_checkpoint",
    "load_model_checkpoint",
    "load_model_state",
]

#: Bumped whenever the model-checkpoint layout or its required metadata changes.
#: Version 2 added the recurrent configuration; version 3 widens the PPO-facing
#: fusion/GRU vector to 512 and adds the player ``charge_norm`` input column.
MODEL_CHECKPOINT_FORMAT_VERSION = 3


class ModelCheckpointError(RuntimeError):
    """Raised when a model checkpoint cannot be written, read or safely matched."""


@dataclass
class LoadedModelCheckpoint:
    """A restored model plus the checkpoint's step and metadata."""

    model: HollowKnightActorCritic
    step: int
    meta: dict[str, Any]


# --------------------------------------------------------------------------- hashing


def _sha256(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def observation_schema_record(observation: ObservationConfig) -> dict[str, Any]:
    """A fingerprint of the observation contract, plus its configuration.

    The environment has no explicit observation schema version, so the fingerprint is taken
    over the contract's own machine-readable structure (array, segment, offset, size,
    bounds, one-hot flag) together with its configuration.  Any change that would move a
    column or resize a one-hot changes it.

    The human-readable ``doc`` text is deliberately excluded: it documents a segment, and
    editing documentation must not reject a checkpoint whose columns are unchanged.
    """
    spec = make_spec(observation)
    config = _clean(dataclasses.asdict(observation))
    arrays = [
        {key: value for key, value in row.items() if key != "doc"}
        for row in spec.describe()
    ]
    return {
        "fingerprint": _sha256({"config": config, "arrays": arrays}),
        "config": config,
    }


def identity_config(config: ModelConfig | Mapping[str, Any]) -> dict[str, Any]:
    """The configuration as it decides checkpoint compatibility.

    ``entity_pooling`` was added after the first checkpoints were written.  The attention
    pooler is the architecture those checkpoints were trained with -- the modules, the
    parameter names and the preset forward are unchanged -- so an attention-pooled model's
    identity is the same whether the key says ``"attention"`` or is absent (the default
    :func:`ModelConfig.from_dict` restores).  The MLP pooler is a different set of modules,
    so it stays in the identity and is still rejected against an attention checkpoint.

    Everything else is compared exactly as stored, so this is a narrow migration for one
    key, not a permissive match.

    ``use_boss_set_encoder`` postdates every checkpoint too.  Its default (``False``) is
    the architecture those checkpoints were trained with, so an absent key and ``False``
    are the same identity; ``True`` selects a different set of modules and parameter
    names and remains a different model.
    """
    data = config.to_dict() if isinstance(config, ModelConfig) else dict(config)
    if data.get("entity_pooling", ENTITY_POOLING_ATTENTION) == ENTITY_POOLING_ATTENTION:
        data.pop("entity_pooling", None)
    if not data.get("use_boss_set_encoder", False):
        data.pop("use_boss_set_encoder", None)
    return data


def architecture_fingerprint(config: ModelConfig, num_actions: int) -> str:
    """A stable hash of everything that decides what a checkpoint's tensors mean."""
    return _sha256(
        {
            "model_format": MODEL_CHECKPOINT_FORMAT_VERSION,
            "config": identity_config(config),
            "num_actions": int(num_actions),
        }
    )


def _clean(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_clean(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _clean(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


# ----------------------------------------------------------------------------- save


def save_model_checkpoint(
    model: HollowKnightActorCritic,
    path: str | Path,
    *,
    step: int = 0,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``model``'s weights and compatibility metadata to ``path`` atomically."""
    config = model.config
    meta: dict[str, Any] = {
        "model_format": MODEL_CHECKPOINT_FORMAT_VERSION,
        "config": config.to_dict(),
        "num_actions": int(model.num_actions),
        "architecture_fingerprint": architecture_fingerprint(config, model.num_actions),
        "fsm_vocabulary": list(model.fsm_vocabulary),
        "fsm_vocabulary_source": FSM_VOCABULARY_SOURCE,
        "fsm_fingerprint": fsm_fingerprint(model.fsm_vocabulary),
        "observation_schema": observation_schema_record(config.observation),
        "torch_version": torch.__version__,
    }
    if extra_meta:
        # The model's own keys win: a caller cannot accidentally overwrite the identity
        # fields that make the checkpoint loadable.
        meta = {**dict(extra_meta), **meta}

    arrays: dict[str, Any] = {}
    for name, tensor in model.state_dict().items():
        if not isinstance(tensor, torch.Tensor):
            raise ModelCheckpointError(
                f"state_dict entry {name!r} is {type(tensor).__name__}, not a tensor; "
                "the checkpoint container stores arrays only"
            )
        arrays[name] = tensor.detach().cpu().numpy()
    try:
        return save_checkpoint(path, step=int(step), arrays=arrays, meta=meta)
    except CheckpointError as exc:  # pragma: no cover - defensive
        raise ModelCheckpointError(f"could not write model checkpoint: {exc}") from exc


# ----------------------------------------------------------------------------- load


def _read(path: str | Path):
    try:
        return load_checkpoint(path)
    except CheckpointError as exc:
        raise ModelCheckpointError(str(exc)) from exc


def _check_format(meta: Mapping[str, Any], path: str | Path) -> None:
    fmt = meta.get("model_format")
    if fmt != MODEL_CHECKPOINT_FORMAT_VERSION:
        raise ModelCheckpointError(
            f"{path} is not a model checkpoint (format {fmt!r}; this build writes "
            f"{MODEL_CHECKPOINT_FORMAT_VERSION})"
        )


def _state_dict_from(checkpoint) -> dict[str, torch.Tensor]:
    return {name: torch.as_tensor(array) for name, array in checkpoint.arrays.items()}


def load_model_checkpoint(
    path: str | Path, *, device: torch.device | str | None = None
) -> LoadedModelCheckpoint:
    """Rebuild the model a checkpoint was written for and load its weights.

    The architecture comes from the checkpoint's own configuration, so it always matches;
    the format version and the architecture fingerprint are verified before any weights are
    read.
    """
    checkpoint = _read(path)
    meta = dict(checkpoint.meta)
    _check_format(meta, path)
    try:
        config = ModelConfig.from_dict(meta["config"])
        num_actions = int(meta["num_actions"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelCheckpointError(
            f"{path} is missing usable model metadata ({exc})"
        ) from exc

    expected = architecture_fingerprint(config, num_actions)
    if meta.get("architecture_fingerprint") != expected:
        raise ModelCheckpointError(
            f"{path}: stored architecture fingerprint does not match its own configuration "
            "(the file is inconsistent or was hand-edited)"
        )

    model = HollowKnightActorCritic(config, num_actions=num_actions)
    try:
        model.load_state_dict(_state_dict_from(checkpoint), strict=True)
    except RuntimeError as exc:
        raise ModelCheckpointError(f"{path}: weights do not fit the architecture: {exc}") from exc
    if device is not None:
        model.to(device)
    return LoadedModelCheckpoint(model=model, step=int(checkpoint.step), meta=meta)


def load_model_state(
    model: HollowKnightActorCritic, path: str | Path, *, device: torch.device | str | None = None
) -> int:
    """Load ``path`` into an existing ``model``, rejecting any incompatibility.

    Raises :class:`ModelCheckpointError` -- naming the difference -- when the checkpoint's
    encoder switches, FSM vocabulary, action count or observation schema do not match the
    model, and when the tensors themselves do not fit (``strict=True``).  Returns the
    checkpoint's step.
    """
    checkpoint = _read(path)
    meta = dict(checkpoint.meta)
    _check_format(meta, path)

    config = model.config
    current = {
        "config": identity_config(config),
        "num_actions": int(model.num_actions),
        "fsm_vocabulary": list(model.fsm_vocabulary),
        "fsm_fingerprint": fsm_fingerprint(model.fsm_vocabulary),
        "observation_schema": observation_schema_record(config.observation)["fingerprint"],
    }
    stored = {
        "config": identity_config(meta.get("config") or {}),
        "num_actions": meta.get("num_actions"),
        "fsm_vocabulary": meta.get("fsm_vocabulary"),
        "fsm_fingerprint": meta.get("fsm_fingerprint"),
        "observation_schema": (meta.get("observation_schema") or {}).get("fingerprint"),
    }

    if stored["config"] != current["config"]:
        raise ModelCheckpointError(
            "checkpoint configuration does not match this model: "
            f"{_describe_mismatch(stored['config'] or {}, current['config'])}"
        )
    if stored["num_actions"] != current["num_actions"]:
        raise ModelCheckpointError(
            f"checkpoint num_actions {stored['num_actions']!r} does not match the model's "
            f"{current['num_actions']!r}"
        )
    if stored["fsm_fingerprint"] != current["fsm_fingerprint"]:
        raise ModelCheckpointError(
            "checkpoint FSM vocabulary does not match this model: checkpoint "
            f"{stored['fsm_vocabulary']!r} vs model {current['fsm_vocabulary']!r} "
            f"(source: {FSM_VOCABULARY_SOURCE})"
        )
    if stored["observation_schema"] != current["observation_schema"]:
        raise ModelCheckpointError(
            "checkpoint observation schema does not match this model's contract; the "
            "observation contract changed since the checkpoint was written"
        )
    if meta.get("architecture_fingerprint") != architecture_fingerprint(
        config, model.num_actions
    ):
        raise ModelCheckpointError(
            f"{path}: stored architecture fingerprint does not match this model"
        )

    try:
        model.load_state_dict(_state_dict_from(checkpoint), strict=True)
    except RuntimeError as exc:
        raise ModelCheckpointError(f"{path}: weights do not fit the architecture: {exc}") from exc
    if device is not None:
        model.to(device)
    return int(checkpoint.step)


def _describe_mismatch(stored: Mapping[str, Any], current: Mapping[str, Any]) -> str:
    keys = sorted(set(stored) | set(current))
    diffs = [
        f"{key}: checkpoint={stored.get(key)!r} model={current.get(key)!r}"
        for key in keys
        if stored.get(key) != current.get(key)
    ]
    return "; ".join(diffs[:8]) if diffs else "(no field-level difference found)"
