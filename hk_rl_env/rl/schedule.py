"""Update scheduling.

The loop that collects experience and the loop that trains on it are separate concerns; a
scheduler is the small, explicit boundary between them -- "given how much has been
collected, is it time to update, and how many updates are due?".  It encodes no
optimisation: it only counts.

The rule it applies, by default: an update becomes due once at least ``min_transitions``
transitions are in the buffer, at least ``batch_size`` are available, and an integral
number of ``update_every_steps`` has elapsed since the last update.  The schedule is
snapshotted through :meth:`state_dict` so a checkpoint restores the cadence exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = ["UpdateSchedule", "UpdateScheduler"]


@dataclass(frozen=True)
class UpdateSchedule:
    """Configuration for :class:`UpdateScheduler`."""

    #: Minimum transitions in the buffer before any update runs (warm-up).
    min_transitions: int = 0
    #: How many environment steps between updates.
    update_every_steps: int = 64
    #: Minimum transitions a single update needs (== the batch size, typically).
    batch_size: int = 32

    def validate(self) -> None:
        if self.min_transitions < 0:
            raise ValueError("min_transitions must be >= 0")
        if self.update_every_steps < 1:
            raise ValueError("update_every_steps must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")


class UpdateScheduler:
    """Stateful decision of when to run an update.

    The state is a single integer (the step of the last update), so it is trivially
    check-pointable and cheap to keep per instance.
    """

    def __init__(self, schedule: UpdateSchedule | None = None) -> None:
        self.schedule = schedule or UpdateSchedule()
        self.schedule.validate()
        self._last_update_step = 0

    @property
    def last_update_step(self) -> int:
        return self._last_update_step

    def should_update(self, *, total_steps: int, buffer_size: int) -> bool:
        """True when at least one update is due right now."""
        return self.updates_due(total_steps=total_steps, buffer_size=buffer_size) > 0

    def updates_due(self, *, total_steps: int, buffer_size: int) -> int:
        """How many updates the schedule has accumulated and not yet run."""
        s = self.schedule
        if buffer_size < s.batch_size or total_steps < s.min_transitions:
            return 0
        elapsed = total_steps - self._last_update_step
        if elapsed < s.update_every_steps:
            return 0
        return max(1, elapsed // s.update_every_steps)

    def note_update(self, *, total_steps: int) -> None:
        """Record that an update ran at ``total_steps`` (advances the cadence)."""
        self._last_update_step = int(total_steps)

    def mark_updated(self, *, total_steps: int, count: int = 1) -> None:
        """Advance the cadence by ``count`` update intervals from ``total_steps``."""
        self._last_update_step = int(total_steps) - max(0, count - 1) * self.schedule.update_every_steps

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict[str, Any]:
        return {"last_update_step": self._last_update_step, "schedule": vars(self.schedule)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._last_update_step = int(state.get("last_update_step", 0))
        schedule = state.get("schedule")
        if isinstance(schedule, Mapping):
            self.schedule = UpdateSchedule(**dict(schedule))
            self.schedule.validate()

    def as_dict(self) -> dict[str, Any]:
        return {
            "min_transitions": self.schedule.min_transitions,
            "update_every_steps": self.schedule.update_every_steps,
            "batch_size": self.schedule.batch_size,
            "last_update_step": self._last_update_step,
        }
