"""Training metrics logging.

A small, dependency-free logging boundary.  The environment ships with **no** deep-learning
framework, so there is no TensorBoard writer here -- writing one would mean importing a
training stack this phase deliberately excludes.  Instead this module defines a
:class:`MetricsWriter` protocol (a TensorBoard ``SummaryWriter`` satisfies the same shape)
and ships two concrete writers that need nothing but the standard library:

* :class:`JsonlMetricsLogger` -- appends one JSON object per record to a file; and
* :class:`InMemoryMetricsLogger` -- keeps records in a list (for tests and inspection).

:func:`flatten_mapping` turns a nested ``{"reward": {"damage_dealt": 1.2}}`` into the flat
``{"reward/damage_dealt": 1.2}`` a scalar logger wants, and :func:`mean_breakdowns`
aggregates a list of :class:`~hk_rl_env.envs.reward.RewardBreakdown` into per-term means.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

__all__ = [
    "MetricsWriter",
    "MetricsRecord",
    "JsonlMetricsLogger",
    "InMemoryMetricsLogger",
    "flatten_mapping",
    "mean_breakdowns",
]


@runtime_checkable
class MetricsWriter(Protocol):
    """Anything that can record a mapping of scalar metrics at a step.

    ``gymnasium``/``torch`` ``SummaryWriter`` objects expose ``add_scalar(tag, value, step)``,
    which the companion loop calls; this protocol is the analogous ``log`` seam for the
    built-in writers.
    """

    def log(self, metrics: Mapping[str, float], step: int) -> None:  # pragma: no cover
        ...


@dataclass(frozen=True)
class MetricsRecord:
    """One logged row: a step and a flat mapping of scalars."""

    step: int
    metrics: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {"step": self.step, "metrics": dict(self.metrics)}


def flatten_mapping(
    mapping: Mapping[str, Any], *, prefix: str = "", separator: str = "/"
) -> dict[str, float]:
    """Flatten a nested mapping into ``{"a/b": value}`` with numeric leaves only.

    Non-numeric leaves (strings, ``None``, nested non-mappings) are skipped rather than
    coerced, so a stray label never becomes a bogus ``0.0`` on a chart.
    """
    out: dict[str, float] = {}

    def walk(node: Mapping[str, Any], path: str) -> None:
        for key, value in node.items():
            tag = f"{path}{separator}{key}" if path else str(key)
            if isinstance(value, Mapping):
                walk(value, tag)
            elif isinstance(value, bool):
                out[tag] = float(value)
            elif isinstance(value, (int, float)):
                out[tag] = float(value)

    walk(mapping, prefix)
    return out


class InMemoryMetricsLogger:
    """Keeps every record in a list.  Deterministic and dependency-free."""

    def __init__(self) -> None:
        self.records: list[MetricsRecord] = []

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        self.records.append(MetricsRecord(step=int(step), metrics=dict(metrics)))

    def latest(self) -> MetricsRecord | None:
        return self.records[-1] if self.records else None

    def series(self, tag: str) -> list[tuple[int, float]]:
        """``[(step, value)]`` for one tag, in logged order."""
        return [(r.step, r.metrics[tag]) for r in self.records if tag in r.metrics]

    def __len__(self) -> int:
        return len(self.records)


class JsonlMetricsLogger:
    """Appends one JSON object per record: ``{"step": n, "metrics": {...}}``.

    Thread-safe (a worker may log from several threads) and flushes every line so a run's
    metrics survive a crash.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        line = json.dumps(
            {"step": int(step), "metrics": {k: float(v) for k, v in metrics.items()}}
        )
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()

    def read(self) -> list[MetricsRecord]:
        if not self.path.exists():
            return []
        records: list[MetricsRecord] = []
        with open(self.path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                records.append(MetricsRecord(step=int(data["step"]), metrics=dict(data["metrics"])))
        return records


def mean_breakdowns(breakdowns: Sequence[Any]) -> dict[str, float]:
    """Per-term mean of a sequence of reward breakdowns, as a flat record.

    Accepts anything exposing ``as_record()`` (a
    :class:`~hk_rl_env.envs.reward.RewardBreakdown`).  Returns ``{}`` for an empty input
    rather than dividing by zero.
    """
    if not breakdowns:
        return {}
    totals: dict[str, float] = {}
    for breakdown in breakdowns:
        for key, value in breakdown.as_record(prefix="").items():
            totals[key] = totals.get(key, 0.0) + float(value)
    n = float(len(breakdowns))
    return {key: value / n for key, value in totals.items()}
