"""The numpy observation -> torch tensor boundary.

The environment emits a ``gymnasium.spaces.Dict`` of fixed-shape numpy arrays; the model
consumes a mapping of torch tensors with a leading batch dimension.  This module is the
single place that conversion happens, so the model never sees a numpy array and the trainer
never reassembles one by hand.

Two conventions are carried across deliberately, because the model's validation depends on
them:

* ``*_mask`` keys are entity *padding* masks and are converted to ``torch.bool``.  They are
  not features: a mask marks which rows are real, and ``1`` means real exactly as the
  observation contract states.
* every other array is a floating-point feature block and is converted to ``float32``,
  whatever dtype it arrived in -- except that a non-floating array under a feature name is
  left integral rather than being silently coerced to a float that the model would then
  accept as a feature.

Nothing here validates the *contents* of an observation: that is
:mod:`model.validation`'s job, and duplicating it here would let the two drift apart.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from hk_rl_env.rl.transition import stack_observations

__all__ = [
    "MASK_SUFFIX",
    "is_mask_key",
    "observation_to_tensors",
    "stacked_observation_tensors",
    "single_observation_tensors",
    "select_observation_batch",
    "to_device",
]


#: Suffix that marks an entity padding mask in the observation contract
#: (``threat_mask``, ``telegraph_mask``, ``terrain_mask``, ``boss_mask``).
MASK_SUFFIX = "_mask"


def is_mask_key(key: str) -> bool:
    """True when an observation key names an entity mask rather than a feature block."""
    return key.endswith(MASK_SUFFIX)


def _convert(key: str, array: np.ndarray) -> torch.Tensor:
    tensor = torch.as_tensor(np.ascontiguousarray(array))
    if is_mask_key(key):
        return tensor.to(torch.bool)
    if tensor.is_floating_point():
        return tensor.to(torch.float32)
    return tensor


def observation_to_tensors(
    observation: Mapping[str, np.ndarray],
    *,
    keys: Iterable[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Convert one *batched* observation (``[B, ...]`` arrays) into tensors.

    ``keys`` restricts the result to the arrays a caller needs -- the trainer passes the
    model's own ``required_keys()``, so a disabled encoder's arrays are never copied.
    """
    selected = list(keys) if keys is not None else list(observation)
    missing = [key for key in selected if key not in observation]
    if missing:
        raise KeyError(
            f"observation is missing key(s) {missing}; it carries {sorted(observation)}"
        )
    return {key: _convert(key, np.asarray(observation[key])) for key in selected}


def stacked_observation_tensors(
    observations: Sequence[Mapping[str, np.ndarray]],
    *,
    keys: Iterable[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Stack a sequence of single-frame observations and convert them in one pass.

    Uses the project's own :func:`~hk_rl_env.rl.transition.stack_observations`, so the
    stacking convention (axis 0, key by key, identical shapes required) is the one the
    replay buffer and ``Batch`` already use.
    """
    stacked = stack_observations(list(observations))
    return observation_to_tensors(stacked, keys=keys)


def single_observation_tensors(
    observation: Mapping[str, np.ndarray],
    *,
    keys: Iterable[str] | None = None,
) -> dict[str, torch.Tensor]:
    """One single-frame observation as a batch of one (``[1, ...]``)."""
    batched = {
        key: np.asarray(value)[None] for key, value in observation.items()
    }
    return observation_to_tensors(batched, keys=keys)


def select_observation_batch(
    tensors: Mapping[str, torch.Tensor], index: Any
) -> dict[str, torch.Tensor]:
    """Index a stacked tensor mapping along the batch dimension.

    Used to slice minibatches out of the rollout's stacked observation, so the full rollout
    is converted to tensors exactly once.
    """
    return {key: value[index] for key, value in tensors.items()}


def to_device(
    tensors: Mapping[str, torch.Tensor], device: torch.device | str
) -> dict[str, torch.Tensor]:
    """Move every tensor in a mapping onto ``device`` (non-blocking when it is CUDA)."""
    target = torch.device(device)
    return {
        key: value.to(target, non_blocking=target.type == "cuda")
        for key, value in tensors.items()
    }
