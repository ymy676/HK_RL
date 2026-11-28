"""Deterministic scaling, clipping and categorical encoding helpers.

Normalisation here is deliberately simple and reproducible: divide by a configured
constant, clip to a configured bound.  No statistic is estimated from data, so the
mapping is identical for every frame and every worker.

Categorical encoding uses one mechanism: a **closed-vocabulary one-hot** over a
configured token list.  The list is the complete set of tokens the field can take, so
there is no trailing "unknown" slot; a label outside the list lights nothing, and the
caller records it as a diagnostic rather than inventing a value.  Missing data stays
distinguishable from present-but-unrecognised data through the entity's validity
bitmask, so an all-zero vector is never ambiguous.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "NAN",
    "clip_value",
    "scaled",
    "one_hot",
    "categorical",
]

NAN = float("nan")

#: Stand-in used for sorting keys when a value is missing.  Chosen so that missing
#: entities sort last, deterministically, without ever being treated as a real value.
SORT_SENTINEL = float("inf")


def clip_value(value: float, low: float, high: float) -> float:
    """Clip a value, mapping NaN to ``low``.

    NaN reaching the observation would poison any downstream arithmetic, so it is
    replaced here -- but only after the caller has recorded the field as invalid in a
    validity bitmask.  The replacement is ``low`` (normally 0.0), which is a documented
    padding value, not a guess at the real number.
    """
    if value is None or math.isnan(value):
        return float(low)
    if value < low:
        return float(low)
    if value > high:
        return float(high)
    return float(value)


def scaled(value: float, normalizer: float, clip: float) -> float:
    """``value / normalizer`` clipped to ``[-clip, clip]``; NaN becomes 0.0."""
    if value is None or math.isnan(value):
        return 0.0
    if normalizer == 0.0:
        return 0.0
    return clip_value(value / normalizer, -clip, clip)


def one_hot(index: int, size: int) -> np.ndarray:
    """A float32 one-hot of length ``size``.  An out-of-range index yields all zeros."""
    out = np.zeros(size, dtype=np.float32)
    if 0 <= index < size:
        out[index] = 1.0
    return out


def categorical(label: str | None, vocab: tuple[str, ...]) -> np.ndarray:
    """One-hot for ``label`` over a *closed* vocabulary.

    There is no "unknown" slot: ``vocab`` is expected to be the complete set of tokens
    the field can take.  A missing label or a label outside ``vocab`` therefore lights
    nothing, and the caller records the out-of-vocabulary case as a diagnostic.
    """
    size = len(vocab)
    if label is None or size == 0:
        return np.zeros(size, dtype=np.float32)
    try:
        index = vocab.index(label)
    except ValueError:
        return np.zeros(size, dtype=np.float32)
    return one_hot(index, size)