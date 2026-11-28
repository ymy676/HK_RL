"""The loss interface -- a boundary, not an algorithm.

This module defines *only* the contract a training step's loss must satisfy, so that any
future algorithm (PPO, a world model, something else) plugs into the loop without the loop
having to change.  It contains **no** concrete loss formula, no network, no gradients and
no optimiser: those are explicitly out of scope for this phase.

The contract:

* a :class:`LossModule` turns a :class:`~hk_rl_env.rl.transition.Batch` (plus optional
  context) into a :class:`LossOutput`;
* a :class:`LossOutput` reports a **total**, the **per-term** losses and a flat mapping of
  **monitoring metrics**.

:func:`combine_terms` and :class:`WeightedSumLoss` are generic *combinators* -- they sum
whatever terms a caller hands them with whatever weights a caller chooses.  They compute
no loss themselves and encode no algorithmic choice; they exist so a concrete module has a
standard way to assemble its terms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

from .transition import Batch

__all__ = [
    "LossOutput",
    "LossModule",
    "combine_terms",
    "WeightedSumLoss",
    "FunctionLoss",
]

#: A term function: ``(batch, context) -> {term: value}``, or ``-> ({term: value},
#: {metric: value})`` when it also produces metrics.
TermFunction = Callable[
    [Batch, "Mapping[str, Any] | None"],
    "Mapping[str, float] | tuple[Mapping[str, float], Mapping[str, float]]",
]


@dataclass
class LossOutput:
    """The result of one loss computation: total, per-term values and metrics.

    ``total`` is the scalar to differentiate.  ``terms`` breaks it into named components
    (so a caller can weight or log them individually).  ``metrics`` is anything extra worth
    streaming -- entropies, explained variance, ratios -- and is *not* part of the total.
    """

    total: float
    terms: Mapping[str, float] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": float(self.total),
            "terms": {k: float(v) for k, v in self.terms.items()},
            "metrics": {k: float(v) for k, v in self.metrics.items()},
        }

    def as_record(self, prefix: str = "loss/") -> dict[str, float]:
        """A flat ``{name: value}`` mapping for a metrics logger."""
        record: dict[str, float] = {f"{prefix}total": float(self.total)}
        record.update({f"{prefix}{k}": float(v) for k, v in self.terms.items()})
        record.update({f"{prefix}{k}": float(v) for k, v in self.metrics.items()})
        return record


@runtime_checkable
class LossModule(Protocol):
    """Anything that turns a batch into a :class:`LossOutput`.

    A protocol (structural type) rather than an ABC: a module only has to *have* a
    ``compute`` method to satisfy it, so a concrete implementation stays free to subclass
    whatever it likes.
    """

    def compute(
        self, batch: Batch, *, context: Mapping[str, Any] | None = None
    ) -> LossOutput:  # pragma: no cover - protocol definition
        ...


def combine_terms(
    terms: Mapping[str, float], weights: Mapping[str, float] | None = None
) -> tuple[float, dict[str, float]]:
    """Weighted sum of named terms.

    Returns ``(total, weighted_terms)``.  A term absent from ``weights`` is weighted by 1.
    This is arithmetic only -- it embodies no learning rule.
    """
    weights = weights or {}
    weighted: dict[str, float] = {
        name: float(value) * float(weights.get(name, 1.0)) for name, value in terms.items()
    }
    total = float(sum(weighted.values()))
    return total, weighted


class WeightedSumLoss:
    """A generic :class:`LossModule` that forwards to a term function and weights it.

    ``term_fn(batch, context) -> mapping`` computes the named terms; this class only sums
    them with the configured weights and copies through any metrics the function returns.
    Used as a building block and in tests; it is not an RL algorithm.
    """

    def __init__(
        self,
        term_fn: "TermFunction",
        *,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        self._term_fn = term_fn
        self._weights = dict(weights or {})

    def compute(
        self, batch: Batch, *, context: Mapping[str, Any] | None = None
    ) -> LossOutput:
        result = self._term_fn(batch, context)
        if isinstance(result, tuple):
            terms, metrics = result
        else:
            terms, metrics = result, {}
        total, weighted = combine_terms(terms, self._weights)
        return LossOutput(total=total, terms=weighted, metrics=dict(metrics))


class FunctionLoss:
    """Adapter that wraps a plain ``callable(batch, context) -> LossOutput``.

    Lets a lambda or a method satisfy :class:`LossModule` without a class, which keeps tests
    and throwaway modules small.
    """

    def __init__(self, fn: Callable[..., LossOutput]) -> None:
        self._fn = fn

    def compute(self, batch: Batch, *, context: Mapping[str, Any] | None = None) -> LossOutput:
        return self._fn(batch, context)
