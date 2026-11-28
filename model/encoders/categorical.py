"""Shared pieces for the encoders.

:class:`OneHotProjection` is the categorical encoder used everywhere a *closed-vocabulary
one-hot* arrives from the observation contract (player facing/state/nail art, threat type
and phase, terrain type).

It is a bias-free linear map from the one-hot to an embedding.  Applied to a one-hot that
is exactly what an embedding-table lookup does, so it *is* a categorical encoding and not a
treatment of a category as a continuous quantity -- but unlike :class:`torch.nn.Embedding`
it needs no index and, crucially, no "unknown" slot.  An all-zero one-hot -- the
environment's documented encoding for a missing or out-of-vocabulary token -- maps to the
zero vector, which is honest: it says "no category", it does not invent one.

The boss FSM is different, and deliberately so: there the task requires an explicit
embedding with a validated, stable index and no fallback, so
:class:`~model.encoders.boss_encoder.BossEncoder` uses :class:`torch.nn.Embedding` and
raises on anything malformed.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import nn

from ..validation import ModelInputError, check_binary_one_hot

__all__ = ["OneHotProjection", "index_buffer"]


def index_buffer(indices: Sequence[int] | Iterable[int]) -> torch.Tensor:
    """A ``long`` index tensor suitable for ``register_buffer``.

    Registered as a buffer (not a plain attribute) so ``model.to(device)`` moves the index
    tensors along with the parameters, and so they are part of ``state_dict``-adjacent
    bookkeeping rather than silently reallocated per forward pass.
    """
    return torch.tensor(list(indices), dtype=torch.long)


class OneHotProjection(nn.Module):
    """Explicit categorical encoding of a closed-vocabulary one-hot field.

    Parameters
    ----------
    num_categories:
        Width of the one-hot field (the size of the closed vocabulary).
    embed_dim:
        Width of the per-field embedding.
    name:
        Field name used in validation errors.
    """

    def __init__(self, num_categories: int, embed_dim: int, *, name: str) -> None:
        super().__init__()
        if num_categories < 1:
            raise ValueError(f"{name}: num_categories must be >= 1, got {num_categories}")
        if embed_dim < 1:
            raise ValueError(f"{name}: embed_dim must be >= 1, got {embed_dim}")
        self.num_categories = int(num_categories)
        self.embed_dim = int(embed_dim)
        self.name = name
        # bias=False: a bias would give an all-zero one-hot a non-zero "category".
        self.projection = nn.Linear(self.num_categories, self.embed_dim, bias=False)

    def forward(self, one_hot: torch.Tensor) -> torch.Tensor:
        if one_hot.shape[-1] != self.num_categories:
            raise ModelInputError(
                f"{self.name} must have {self.num_categories} columns, got "
                f"{tuple(one_hot.shape)}"
            )
        check_binary_one_hot(one_hot, name=self.name)
        return self.projection(one_hot)
