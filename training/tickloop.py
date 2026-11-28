"""A wall-clock tick loop: decide at a fixed rate instead of following the producer.

The collector's normal shape is *synchronous per instance*: a worker thread blocks
until the game produces a decision frame, runs inference, submits, and repeats.  Its
rate is therefore whatever that serial chain costs, and every worker pays its own
inference gather.

This module implements the alternative the pacing discussion points at: **one thread,
one clock**.  Every ``1 / tick_hz`` seconds it takes each instance's newest available
frame (never waiting for one), batches every fresh instance into a single inference
call, submits the resulting actions, and scores the interval between consecutive
decision frames.  The game keeps running independently; the action is level-based, so
"hold the previous buttons until replaced" is exactly what a skipped tick does.

What the loop guarantees
------------------------
* **One forward per tick.**  All ready instances are inferred together.
* **No transition without a fresh frame.**  A :class:`LatestStatus` other than
  ``FRAME`` contributes no row, no action and no decision; the previous action stays
  held.  The reader's duplicate/out-of-order policies remain the gate, so the same
  ``frame_id`` can never be acted on twice.
* **One refused observation does not kill the tick.**  ``infer`` may return ``None``
  for a row it will not act on (the model rejected the observation).  That instance is
  counted as ``refused`` and skipped; the other rows still act.
* **No catch-up bursts.**  If a tick overruns its slot, the schedule re-phases from
  the tick's end instead of firing the missed ticks back to back.  Overruns and
  re-phases are counted, not hidden.
* **Every tick is measured.**  Read/build, inference, submit and ack-drain are timed
  separately, and the report keeps the full distribution -- a mean inside the period
  proves nothing when the p99 is not.

This module does not train, reset fights, or decide when to stop collecting.  It
exists to answer one question on a real run: can a tick fit in ``1 / tick_hz`` at the
requested p95/p99, and what does the game clock actually deliver?
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

from hk_rl_env.state.reader import LatestRead

__all__ = [
    "REFUSED_STATUS",
    "TickEnv",
    "TickLoopError",
    "TickReport",
    "TickSample",
    "percentile",
    "run_tick_loop",
]

#: A frame the caller's inference refused (an observation the model will not accept).
#: The row produces no action and no transition; the previous held action stays.
REFUSED_STATUS = "refused"


class TickLoopError(RuntimeError):
    """The loop was given inconsistent inputs (bad rate, misaligned inference)."""


class TickEnv(Protocol):
    """One instance as the tick loop sees it.

    ``observe`` builds the observation from the frame the loop just read, and
    ``submit`` transmits the action chosen for that frame.  ``pump`` drains
    acknowledgements without blocking; the loop calls it once per tick so a tick
    never waits on the game.
    """

    instance_id: str

    def read_latest(self) -> LatestRead: ...

    def observe(self, frame: Any) -> Mapping[str, Any]: ...

    def submit(self, step: Any, *, frame_id: int | None) -> None: ...

    def pump(self) -> None: ...


@dataclass
class TickSample:
    """One instance's outcome for one tick."""

    instance_id: str
    status: str
    frame_id: int | None = None
    state_ts: float | None = None
    #: Producer-clock seconds since this instance's previous *acted* frame; None
    #: until the second.  The producer stamps ``Time.realtimeSinceStartup`` (unscaled
    #: by ``game_speed``), so this is *not* game time; see ``TickReport.summary``.
    state_dt: float | None = None
    #: Wall time since this instance's previous submitted action.
    wall_dt: float | None = None
    #: Complete records this read consumed without parsing.
    lines_skipped: int = 0
    acted: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "status": self.status,
            "frame_id": self.frame_id,
            "state_dt_s": self.state_dt,
            "wall_dt_s": self.wall_dt,
            "lines_skipped": self.lines_skipped,
            "acted": self.acted,
        }


@dataclass
class TickRecord:
    """One tick's timing and per-instance outcome."""

    index: int
    started: float
    duration_s: float
    read_build_s: float
    infer_s: float
    submit_s: float
    ack_s: float
    overrun: bool
    samples: list[TickSample] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "started": self.started,
            "duration_ms": 1000.0 * self.duration_s,
            "read_build_ms": 1000.0 * self.read_build_s,
            "infer_ms": 1000.0 * self.infer_s,
            "submit_ms": 1000.0 * self.submit_s,
            "ack_ms": 1000.0 * self.ack_s,
            "overrun": self.overrun,
            "samples": [sample.as_dict() for sample in self.samples],
        }


@dataclass
class TickReport:
    """Everything one experiment run measured.  ``summary()`` is the decision view."""

    tick_hz: float
    period_s: float
    requested_duration_s: float
    started: float = 0.0
    ended: float = 0.0
    stopped_reason: str = ""
    #: Free-text device label for the report (the loop itself is device-agnostic).
    device: str = ""
    rephases: int = 0
    ticks: list[TickRecord] = field(default_factory=list)

    # ------------------------------------------------------------- aggregation
    @property
    def wall_s(self) -> float:
        return max(0.0, self.ended - self.started)

    @property
    def samples(self) -> list[TickSample]:
        return [sample for tick in self.ticks for sample in tick.samples]

    def _per_instance(self) -> dict[str, dict[str, Any]]:
        per: dict[str, dict[str, Any]] = {}
        for sample in self.samples:
            entry = per.setdefault(
                sample.instance_id,
                {
                    "decisions": 0,
                    "first_state_ts": None,
                    "last_state_ts": None,
                    "state_dt": [],
                    "wall_dt": [],
                    "lines_skipped": 0,
                    "statuses": {},
                },
            )
            entry["statuses"][sample.status] = entry["statuses"].get(sample.status, 0) + 1
            entry["lines_skipped"] += sample.lines_skipped
            if not sample.acted:
                continue
            entry["decisions"] += 1
            if sample.state_ts is not None:
                if entry["first_state_ts"] is None:
                    entry["first_state_ts"] = sample.state_ts
                entry["last_state_ts"] = sample.state_ts
            if sample.state_dt is not None:
                entry["state_dt"].append(sample.state_dt)
            if sample.wall_dt is not None:
                entry["wall_dt"].append(sample.wall_dt)
        return per

    def summary(self) -> dict[str, Any]:
        """The report a person reads: distributions first, means only as context."""
        ticks = self.ticks
        durations = [tick.duration_s for tick in ticks]
        infer = [tick.infer_s for tick in ticks]
        overruns = sum(1 for tick in ticks if tick.overrun)
        samples = self.samples
        status_counts: dict[str, int] = {}
        for sample in samples:
            status_counts[sample.status] = status_counts.get(sample.status, 0) + 1

        per_instance: dict[str, Any] = {}
        for instance_id, entry in self._per_instance().items():
            state_dt = entry["state_dt"]
            wall_dt = entry["wall_dt"]
            state_span = (
                entry["last_state_ts"] - entry["first_state_ts"]
                if entry["last_state_ts"] is not None
                and entry["first_state_ts"] is not None
                else 0.0
            )
            decisions = entry["decisions"]
            per_instance[instance_id] = {
                "decisions": decisions,
                "producer_span_s": state_span,
                # Per second of the producer's own (real-time) clock.  Divide by
                # ``episode.game_speed`` for decisions per game second; the loop does
                # not know the multiplier, so it must not call this a game rate.
                "decisions_per_producer_s": (
                    (decisions - 1) / state_span if decisions > 1 and state_span > 0 else 0.0
                ),
                "decisions_per_wall_s": _rate_from_deltas(decisions, wall_dt),
                "state_dt_ms": _distribution(1000.0 * x for x in state_dt),
                "wall_dt_ms": _distribution(1000.0 * x for x in wall_dt),
                "lines_skipped": entry["lines_skipped"],
                "statuses": entry["statuses"],
            }

        return {
            "tick_hz": self.tick_hz,
            "device": self.device,
            "period_ms": 1000.0 * self.period_s,
            "wall_s": self.wall_s,
            "requested_duration_s": self.requested_duration_s,
            "stopped_reason": self.stopped_reason,
            "ticks": len(ticks),
            # Measured over tick *starts*: the last tick's own tail is not part of
            # the schedule, and dividing by the loop's wall span would understate it.
            "actual_hz": _rate_from_starts(ticks),
            "tick_ms": _distribution(1000.0 * x for x in durations),
            "infer_ms": _distribution(1000.0 * x for x in infer),
            "overruns": overruns,
            "overrun_rate": overruns / len(ticks) if ticks else 0.0,
            "rephases": self.rephases,
            "ticks_with_frames": sum(
                1 for tick in ticks if any(sample.acted for sample in tick.samples)
            ),
            "decisions": sum(1 for sample in samples if sample.acted),
            "statuses": status_counts,
            "instances": per_instance,
        }

    def as_dict(self, *, include_ticks: bool = False) -> dict[str, Any]:
        data = {"summary": self.summary()}
        if include_ticks:
            data["ticks"] = [tick.as_dict() for tick in self.ticks]
        return data


def _rate_from_starts(ticks: Sequence[TickRecord]) -> float:
    if len(ticks) < 2:
        return 0.0
    span = ticks[-1].started - ticks[0].started
    return (len(ticks) - 1) / span if span > 0 else 0.0


def _rate_from_deltas(count: int, deltas: Sequence[float]) -> float:
    """Events per second from the intervals between them (the first has no interval)."""
    if count < 2:
        return 0.0
    span = sum(deltas)
    return (count - 1) / span if span > 0 else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile.  ``q`` is 0..100; empty input gives 0.0."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * (max(0.0, min(100.0, q)) / 100.0)
    low = int(math.floor(position))
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return float(ordered[low]) * (1.0 - fraction) + float(ordered[high]) * fraction


def _distribution(values: Any) -> dict[str, float]:
    data = list(values)
    if not data:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "n": len(data),
        "p50": percentile(data, 50),
        "p95": percentile(data, 95),
        "p99": percentile(data, 99),
        "max": float(max(data)),
    }


def run_tick_loop(
    envs: Sequence[TickEnv],
    infer: Callable[[Sequence[tuple[TickEnv, Mapping[str, Any]]]], Sequence[Any]],
    *,
    tick_hz: float,
    duration_s: float,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
    stop: Callable[[], bool] | None = None,
) -> TickReport:
    """Run ``envs`` at ``tick_hz`` for ``duration_s`` and return the measurements.

    ``infer`` receives the ready ``(env, observation)`` rows in order and must return
    one step per row, in the same order.  It may carry recurrent state internally; the
    loop is deliberately agnostic about the policy's shape.

    The schedule is anchored on the target, not on when the previous tick ended: a
    tick that finishes early waits, and a tick that overruns re-phases instead of
    firing the missed slots back-to-back.  Sleeping is delegated so tests can drive a
    fake clock deterministically.

    The clock defaults to :func:`time.perf_counter`, not ``time.monotonic``: on
    Windows ``monotonic`` is ``GetTickCount64`` with a 15.6 ms quantum, coarser than
    the tick period itself, which would quantize both the schedule and every timing.
    """
    if not envs:
        raise TickLoopError("run_tick_loop needs at least one environment")
    if tick_hz <= 0:
        raise TickLoopError(f"tick_hz must be > 0, got {tick_hz}")
    if duration_s <= 0:
        raise TickLoopError(f"duration_s must be > 0, got {duration_s}")

    period = 1.0 / tick_hz
    report = TickReport(
        tick_hz=float(tick_hz),
        period_s=period,
        requested_duration_s=float(duration_s),
        started=clock(),
    )
    deadline = report.started + float(duration_s)
    # The wall deadline alone is float-sensitive at the boundary (0.9 + 0.1 is not 1.0),
    # so the requested rate also fixes the tick budget: ``duration * hz`` ticks.  A slow
    # loop still stops on the deadline first, which is what keeps an overrun from
    # silently extending the experiment.
    max_ticks = max(1, int(round(float(duration_s) * float(tick_hz))))
    next_tick = report.started
    last_state_ts: dict[str, float] = {}
    last_submit: dict[str, float] = {}
    index = 0

    while True:
        now = clock()
        if now >= deadline:
            report.stopped_reason = "deadline"
            break
        if stop is not None and stop():
            report.stopped_reason = "stop"
            break
        if index >= max_ticks:
            report.stopped_reason = "tick_budget"
            break
        if now < next_tick:
            # ``sleep`` is allowed to return early (coarse timers, interrupted waits).
            # A tick must never start before its slot, or the measured rate runs ahead
            # of the requested one and the schedule silently drifts.
            stopped = False
            while now < next_tick:
                sleep(next_tick - now)
                now = clock()
                if now >= deadline:
                    report.stopped_reason = "deadline"
                    stopped = True
                    break
            if stopped:
                break

        tick_start = now
        samples: list[TickSample] = []
        rows: list[tuple[TickEnv, Any, Mapping[str, Any], TickSample]] = []

        read_start = clock()
        for env in envs:
            read = env.read_latest()
            frame = read.frame
            sample = TickSample(
                instance_id=env.instance_id,
                status=read.status.value,
                frame_id=(
                    None if frame is None else getattr(frame.canonical, "frame_id", None)
                ),
                state_ts=(
                    None if frame is None else getattr(frame.canonical, "timestamp", None)
                ),
                lines_skipped=int(read.lines_skipped),
            )
            samples.append(sample)
            if frame is not None:
                rows.append((env, frame, env.observe(frame), sample))
        read_build = clock() - read_start

        infer_s = 0.0
        submit_s = 0.0
        ack_s = 0.0
        if rows:
            infer_start = clock()
            steps = list(infer([(env, observation) for env, _f, observation, _s in rows]))
            infer_s = clock() - infer_start
            if len(steps) != len(rows):
                raise TickLoopError(
                    f"infer returned {len(steps)} step(s) for {len(rows)} row(s)"
                )
            submit_start = clock()
            for (env, frame, _observation, sample), step in zip(rows, steps, strict=True):
                if step is None:
                    # The model refused this observation.  Keep the previous action
                    # held and record why; the rest of the batch still decides.
                    sample.status = REFUSED_STATUS
                    continue
                submitted = clock()
                env.submit(
                    step,
                    frame_id=getattr(frame.canonical, "frame_id", None),
                )
                sample.acted = True
                if sample.state_ts is not None:
                    previous = last_state_ts.get(env.instance_id)
                    if previous is not None:
                        sample.state_dt = sample.state_ts - previous
                    last_state_ts[env.instance_id] = sample.state_ts
                previous_wall = last_submit.get(env.instance_id)
                if previous_wall is not None:
                    sample.wall_dt = submitted - previous_wall
                last_submit[env.instance_id] = submitted
            submit_s = clock() - submit_start

        ack_start = clock()
        for env in envs:
            env.pump()
        ack_s = clock() - ack_start

        ended = clock()
        duration = ended - tick_start
        report.ticks.append(
            TickRecord(
                index=index,
                started=tick_start,
                duration_s=duration,
                read_build_s=read_build,
                infer_s=infer_s,
                submit_s=submit_s,
                ack_s=ack_s,
                overrun=duration > period,
                samples=samples,
            )
        )
        index += 1

        next_tick += period
        if next_tick <= ended:
            report.rephases += 1
            next_tick = ended + period

    report.ended = clock()
    return report
