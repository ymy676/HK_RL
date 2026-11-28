"""Input validation for the model's forward pass.

The model's contract is the environment's observation contract
(:mod:`hk_rl_env.observation.spec`).  Everything that arrives at ``forward`` is checked
against it *before the forward returns*: required keys, batch dimension, tensor rank,
feature width, dtype, finiteness, mask shape, binary-valued flags, the all-zero padding
convention, and FSM membership.  Shape and dtype checks raise immediately; value checks
are deferred to a :func:`validation_scope` so the whole forward pass costs **one** host
synchronisation instead of one per check.

That distinction is a performance fix, not a contract change.  A check such as
``bool(((tensor == 0) | (tensor == 1)).all())`` forces a CUDA synchronisation, measured at
~0.9 ms each on a Windows/WDDM host; a forward used to run roughly twenty of them, which
made a sub-millisecond model take ~20 ms regardless of batch size.  Inside a scope every
predicate is computed eagerly but inspected once, in call order -- so a malformed input
still raises the same error object, with the same message, from the same field order.  No
output can escape: :meth:`ValidationScope.raise_if_invalid` runs before ``forward``
returns.

The rule the whole module follows is the project's own: **raise a descriptive error rather
than silently fabricating state**.  A malformed one-hot, a NaN, a padded row that is not
zero or an FSM value with no slot lit is an error the caller can act on -- never something
to be coerced into a plausible-looking observation.

Errors
------
* :class:`ModelInputError` -- a malformed model input.
* :class:`FSMValidationError` -- a boss FSM value that is missing, malformed or outside the
  vocabulary.  A subclass of :class:`ModelInputError` so a caller can catch either.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch

__all__ = [
    "ModelInputError",
    "FSMValidationError",
    "ValidationScope",
    "validation_scope",
    "check_value",
    "require_mapping",
    "require_keys",
    "feature_tensor",
    "mask_tensor",
    "binary_tensor",
    "check_padding_is_zero",
    "check_binary_one_hot",
]


class ModelInputError(ValueError):
    """Raised when an observation handed to the model is malformed."""


class FSMValidationError(ModelInputError):
    """Raised when a boss FSM value is missing, malformed or outside the vocabulary."""


# ----------------------------------------------------------------------- deferral


class ValidationScope:
    """Collects a forward pass's value checks so they cost one device synchronisation.

    Checks are evaluated in the order they were added, and only when
    :meth:`raise_if_invalid` runs.  A failing check raises exactly the error its predicate
    and message describe; the detail builders (which may themselves read device tensors)
    run only on that failure path.
    """

    __slots__ = ("pending",)

    def __init__(self) -> None:
        self.pending: list[
            tuple[str, Callable[[], torch.Tensor], Callable[[], str] | str, type[Exception]]
        ] = []

    def add(
        self,
        name: str,
        predicate: Callable[[], torch.Tensor],
        message: Callable[[], str] | str,
        error: type[Exception],
    ) -> None:
        self.pending.append((name, predicate, message, error))

    def raise_if_invalid(self) -> None:
        """Evaluate every pending check and raise the first failure, in call order."""
        if not self.pending:
            return
        pending, self.pending = self.pending, []
        with torch.no_grad():
            predicates = [predicate() for _, predicate, _, _ in pending]
            if bool(torch.stack([p.reshape(()) for p in predicates]).all()):
                return
            for (_, _, message, error), result in zip(pending, predicates):
                if not bool(result):
                    raise error(message() if callable(message) else message)


#: The scope active on this thread.  A forward pass runs on one thread (the inference
#: batcher owns one, the trainer and the eval runner own others), so a thread-local scope
#: is enough and keeps concurrent callers isolated.
_scope = threading.local()


@contextmanager
def validation_scope() -> Iterator[ValidationScope]:
    """Defer value checks made inside the block; flush on the scope's ``raise_if_invalid``.

    Nested use restores the outer scope.  If the block raises, its pending checks are never
    flushed: the exception already explains the failure, and no result escapes.
    """
    previous = getattr(_scope, "current", None)
    scope = ValidationScope()
    _scope.current = scope
    try:
        yield scope
    finally:
        _scope.current = previous


def check_value(
    name: str,
    predicate: Callable[[], torch.Tensor],
    message: Callable[[], str] | str,
    *,
    error: type[Exception] = ModelInputError,
) -> None:
    """Register one value check, or run it now when no scope is active.

    ``predicate`` is called later (inside ``torch.no_grad``), so it never joins the
    training graph.  ``message`` may be a callable, evaluated only on failure -- that is
    what lets a caller build the detailed error (offending rows, values) without paying
    for it on every frame.
    """
    scope = getattr(_scope, "current", None)
    if scope is not None:
        scope.add(name, predicate, message, error)
        return
    with torch.no_grad():
        if not bool(predicate()):
            raise error(message() if callable(message) else message)


# --------------------------------------------------------------------------- keys


def require_mapping(obs: Any) -> Mapping[str, Any]:
    """The observation must be a mapping of arrays (a Gymnasium ``Dict`` observation)."""
    if not isinstance(obs, Mapping):
        raise ModelInputError(
            "observation must be a mapping of arrays (got "
            f"{type(obs).__name__}); expected keys such as 'player' and 'boss'"
        )
    return obs


def require_keys(obs: Mapping[str, Any], required: Sequence[str], *, context: str) -> None:
    """Every key in ``required`` must be present in ``obs``.

    The message names the encoder that needs each key, so a caller who forgot a mask or
    disabled the wrong encoder can see why.
    """
    missing = [key for key in required if key not in obs]
    if missing:
        raise ModelInputError(
            f"observation is missing required key(s) {missing} for {context}; "
            f"required keys are {list(required)}"
        )


# ------------------------------------------------------------------------ tensors


def _to_tensor(value: Any, *, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value)
    raise ModelInputError(
        f"{name} must be a torch.Tensor or numpy.ndarray, got {type(value).__name__}"
    )


def _move(tensor: torch.Tensor, dtype: torch.dtype | None, device: torch.device | str | None):
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype=dtype)
    if device is not None:
        tensor = tensor.to(device=device)
    return tensor


def feature_tensor(
    value: Any,
    *,
    name: str,
    last_dim: int,
    ndim: int,
    batch: int | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Validate and return a floating-point feature tensor.

    ``ndim`` is 2 for ``[B, F]`` arrays (``player``, ``boss``) and 3 for ``[B, N, F]``
    entity arrays (``threats``, ``telegraphs``, ``terrain``).  The last dimension must be
    exactly ``last_dim`` -- the width the observation contract defines -- so a model built
    against a different vocabulary or contract cannot silently consume the wrong slice.
    """
    tensor = _to_tensor(value, name=name)
    if tensor.ndim != ndim:
        raise ModelInputError(
            f"{name} must have {ndim} dimensions, got shape {tuple(tensor.shape)}"
        )
    if tensor.shape[-1] != last_dim:
        raise ModelInputError(
            f"{name} must have {last_dim} features in its last dimension, "
            f"got shape {tuple(tensor.shape)}"
        )
    if batch is not None and tensor.shape[0] != batch:
        raise ModelInputError(
            f"{name} has batch size {tensor.shape[0]}, expected {batch}"
        )
    if not tensor.is_floating_point():
        raise ModelInputError(
            f"{name} must be a floating-point tensor, got dtype {tensor.dtype}"
        )
    tensor = _move(tensor, dtype, device)
    check_value(
        f"{name}.finite",
        lambda: torch.isfinite(tensor).all(),
        lambda: (
            f"{name} contains {int((~torch.isfinite(tensor)).sum())} non-finite value(s) "
            "(NaN or inf); the observation contract requires finite features"
        ),
    )
    return tensor


def mask_tensor(
    value: Any,
    *,
    name: str,
    batch: int,
    length: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Validate and return a boolean entity mask of shape ``[B, length]``.

    ``1``/``True`` marks a real entity and ``0``/``False`` marks padding -- the
    environment's mask convention.  Any other value is an error: a mask that is not binary
    cannot be interpreted, and guessing would silently drop or invent entities.
    """
    tensor = _to_tensor(value, name=name)
    if tensor.ndim != 2:
        raise ModelInputError(
            f"{name} must have 2 dimensions [batch, entities], got shape "
            f"{tuple(tensor.shape)}"
        )
    if tuple(tensor.shape) != (batch, length):
        raise ModelInputError(
            f"{name} must have shape ({batch}, {length}), got {tuple(tensor.shape)}"
        )
    if tensor.is_floating_point():
        check_value(
            f"{name}.finite",
            lambda: torch.isfinite(tensor).all(),
            f"{name} contains non-finite value(s)",
        )
        check_value(
            f"{name}.binary",
            lambda: ((tensor == 0) | (tensor == 1)).all(),
            (
                f"{name} must contain only 0/1 values (a MultiBinary mask); "
                "other values cannot be interpreted as entity padding"
            ),
        )
    elif tensor.dtype != torch.bool and not torch.is_floating_point(tensor):
        check_value(
            f"{name}.binary",
            lambda: ((tensor == 0) | (tensor == 1)).all(),
            f"{name} must contain only 0/1 values",
        )
    mask = tensor.to(dtype=torch.bool)
    if device is not None:
        mask = mask.to(device=device)
    return mask


def binary_tensor(
    value: Any, *, name: str, expected_last_dim: int, ndim: int = 2
) -> torch.Tensor:
    """Validate a boolean-valued feature block (flags such as ``has_boss``).

    The observation contract writes booleans as ``0.0``/``1.0``.  Anything else is an
    error rather than being thresholded into a truth value.
    """
    tensor = _to_tensor(value, name=name)
    if tensor.ndim != ndim:
        raise ModelInputError(
            f"{name} must have {ndim} dimensions, got shape {tuple(tensor.shape)}"
        )
    if tensor.shape[-1] != expected_last_dim:
        raise ModelInputError(
            f"{name} must have {expected_last_dim} columns, got {tuple(tensor.shape)}"
        )
    check_value(
        f"{name}.binary",
        lambda: ((tensor == 0) | (tensor == 1)).all(),
        f"{name} must contain only 0.0/1.0 values (a boolean feature block)",
    )
    return tensor

# ------------------------------------------------------------------------ padding


def check_padding_is_zero(features: torch.Tensor, mask: torch.Tensor, *, name: str) -> None:
    """Padded rows must be exactly zero, as the observation contract states.

    The mask already keeps padding out of every aggregation; this check makes the
    agreement between a ``0`` mask bit and an all-zero row explicit, so a producer bug
    that left a stale entity in a padded slot fails loudly instead of being masked away.
    """
    if features.shape[:2] != mask.shape:
        raise ModelInputError(
            f"{name}: feature shape {tuple(features.shape)} does not match mask shape "
            f"{tuple(mask.shape)}"
        )
    if features.numel() == 0:
        return
    padded = ~mask
    check_value(
        f"{name}.padded_zero",
        lambda: (features.abs() * padded.unsqueeze(-1).to(features.dtype)).amax() <= 0,
        (
            f"{name}: a row whose mask bit is 0 is not all-zero; the observation "
            "contract requires padded rows to be exactly 0.0"
        ),
    )


def check_binary_one_hot(tensor: torch.Tensor, *, name: str) -> None:
    """A closed-vocabulary one-hot must be binary and light at most one slot.

    An all-zero vector is *not* an error here: the environment documents that a missing or
    out-of-vocabulary token lights no slot, and that is a valid observation.  Two lit
    slots, or a value that is neither 0 nor 1, is malformed.
    """
    check_value(
        f"{name}.binary",
        lambda: ((tensor == 0) | (tensor == 1)).all(),
        f"{name} must be a 0/1 one-hot, but contains a value outside {{0, 1}}",
    )
    if tensor.numel():
        check_value(
            f"{name}.one_lit",
            lambda: tensor.sum(dim=-1).max() <= 1.0,
            (
                f"{name} must light at most one category slot, but at least one row "
                "lights more than one"
            ),
        )
