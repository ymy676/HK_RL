"""Stage 1 of the state pipeline: incremental, robust JSONL file reading.

The reader owns exactly one concern — turning a growing file into a bounded,
in-order, de-duplicated stream of validated frames — and never touches Gym, actions
or models.

Properties implemented here (phase contract sections 5 and 5.1):

===============  ==========================================================
partial lines    retained as bytes until the terminating newline arrives
malformed JSON   skipped, counted, and reported as an :class:`Issue`
missing fields   delegated to the validator; never defaulted silently
invalid types    delegated to the validator; never coerced
incomplete       entity records carried with cleared validity bits
duplicates       a repeated ``frame_id`` is dropped, never a new transition
out-of-order     documented policy (reject / accept / accept-if-newer)
truncation       detected via size shrink; offset and frame tracking reset
replacement      detected via file identity change; treated like truncation
restart/shutdown ``close()`` / ``reset()``; the handle is never left dangling
bounded memory   capped partial buffer, capped chunk, capped batch
efficiency       byte-offset tailing; bytes are read once, never re-scanned
===============  ==========================================================

Freshness uses the reader's own monotonic clock, because the producer's ``timestamp``
is ``Time.realtimeSinceStartup`` (a per-process game clock) and cannot be compared
against wall-clock time.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable

from ..config import OutOfOrderPolicy, ReaderConfig
from .parser import PARSE_BAD_JSON, PARSE_NOT_OBJECT, parse_line
from .schema import Issue, ReaderHealth, Severity, StateEnvelope
from .validate import DEFAULT_MAX_ENTITIES_PER_LIST, validate_record

__all__ = ["JsonlStateReader", "LatestRead", "LatestStatus", "ReaderStats"]

LOG = logging.getLogger("hk_rl_env.state.reader")


class LatestStatus(str, Enum):
    """Why :meth:`JsonlStateReader.read_latest` did or did not return a frame.

    A bare ``None`` collapses "nothing new yet", "the newest frame is unusable" and
    "the stream advanced but the policy rejected it" into one answer.  A tick loop
    needs them apart: only the first is a game that has not moved, the second is a
    broken or transitional frame, and the third means the reader is being fed frames
    it must not act on.
    """

    #: A fresh frame was returned.
    FRAME = "frame"
    #: Nothing new was appended and no complete record was buffered.
    NO_NEW_DATA = "no_new_data"
    #: Bytes arrived, but the trailing record has no newline yet.
    PARTIAL_ONLY = "partial_only"
    #: The newest record parsed, but carried no usable player state.
    UNUSABLE = "unusable"
    #: The newest record repeats the last accepted ``frame_id``.
    DUPLICATE = "duplicate"
    #: The newest record is older than the last accepted frame and was rejected.
    OUT_OF_ORDER = "out_of_order"
    #: The newest record is not valid JSON, or not a JSON object.
    MALFORMED = "malformed"
    #: Every candidate record in this read was oversized and dropped.
    OVERSIZED = "oversized"
    #: Only blank lines were available.
    EMPTY = "empty"
    #: The state file does not exist (yet).
    NO_FILE = "no_file"
    #: The state file could not be read.
    IO_ERROR = "io_error"
    #: The reader is closed.
    CLOSED = "closed"


@dataclass(frozen=True)
class LatestRead:
    """One :meth:`JsonlStateReader.read_latest` call: the frame (or not) and why.

    ``lines_skipped`` and ``bytes_read`` are **per call**, not lifetime counters --
    they are what makes a tick's cost attributable when the loop logs each tick.
    """

    frame: StateEnvelope | None
    status: LatestStatus
    lines_skipped: int = 0
    bytes_read: int = 0

    @property
    def fresh(self) -> bool:
        return self.frame is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "frame_id": None if self.frame is None else self.frame.canonical.frame_id,
            "lines_skipped": self.lines_skipped,
            "bytes_read": self.bytes_read,
        }


@dataclass
class ReaderStats:
    """Counters describing everything the reader has seen.  Cheap to copy."""

    lines_read: int = 0
    #: Complete lines consumed by ``read_latest`` without being parsed -- the stream
    #: between two decisions.  :meth:`JsonlStateReader.poll` never increments it.
    lines_skipped: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    malformed_records: int = 0
    empty_lines: int = 0
    duplicate_frames: int = 0
    out_of_order_frames: int = 0
    missing_frame_id: int = 0
    unusable_frames: int = 0
    oversized_lines: int = 0
    truncations: int = 0
    file_replacements: int = 0
    io_errors: int = 0
    bytes_read: int = 0
    validation_issues: int = 0
    stale_polls: int = 0

    last_frame_id: int | None = None
    last_timestamp: float | None = None
    last_accept_monotonic: float | None = None
    generation: int = 1
    health: ReaderHealth = ReaderHealth.NO_FILE

    #: Last few issues, bounded, for diagnostics without unbounded memory growth.
    recent_issues: list[Issue] = field(default_factory=list)
    max_recent_issues: int = 20

    def note_issue(self, issue: Issue) -> None:
        self.validation_issues += 1
        self.recent_issues.append(issue)
        if len(self.recent_issues) > self.max_recent_issues:
            del self.recent_issues[: len(self.recent_issues) - self.max_recent_issues]

    def as_dict(self) -> dict[str, Any]:
        return {
            "lines_read": self.lines_read,
            "lines_skipped": self.lines_skipped,
            "records_accepted": self.records_accepted,
            "records_rejected": self.records_rejected,
            "malformed_records": self.malformed_records,
            "empty_lines": self.empty_lines,
            "duplicate_frames": self.duplicate_frames,
            "out_of_order_frames": self.out_of_order_frames,
            "missing_frame_id": self.missing_frame_id,
            "unusable_frames": self.unusable_frames,
            "oversized_lines": self.oversized_lines,
            "truncations": self.truncations,
            "file_replacements": self.file_replacements,
            "io_errors": self.io_errors,
            "bytes_read": self.bytes_read,
            "validation_issues": self.validation_issues,
            "stale_polls": self.stale_polls,
            "last_frame_id": self.last_frame_id,
            "last_timestamp": self.last_timestamp,
            "generation": self.generation,
            "health": self.health.value,
            "recent_issues": [i.as_dict() for i in self.recent_issues],
        }


class JsonlStateReader:
    """Incremental reader for the mod's ``rl_state.jsonl``.

    Parameters
    ----------
    path:
        File to tail.  It does not have to exist yet: the reader reports
        :data:`ReaderHealth.NO_FILE` and recovers when it appears.
    config:
        :class:`~hk_rl_env.config.ReaderConfig`.
    clock / sleep:
        Injectable time source and sleeper.  Tests drive them with a fake clock so
        every timeout path is exercised deterministically and nothing blocks.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        config: ReaderConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        max_entities_per_list: int = DEFAULT_MAX_ENTITIES_PER_LIST,
    ) -> None:
        self.path = Path(path)
        self.config = config or ReaderConfig()
        self._clock = clock
        self._sleep = sleep
        self._max_entities = max_entities_per_list

        self.stats = ReaderStats()
        self._fh = None
        self._offset = 0
        self._buffer = b""
        self._identity: tuple[int, int, int] | None = None
        #: Size from the last successful ``os.stat``.  ``_read_chunk`` uses it to read
        #: only the bytes that actually exist: asking a buffered file for 8 MB at EOF
        #: allocates and touches an 8 MB buffer (~1.2 ms here) for zero bytes.
        self._known_size: int | None = None
        self._closed = False
        self._last: StateEnvelope | None = None
        self._last_io_error: str | None = None

    # ------------------------------------------------------------------ lifecycle

    def close(self) -> None:
        """Release the file handle.  Idempotent; safe to call from ``finally``."""
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError as exc:  # pragma: no cover - defensive
                LOG.debug("reader close failed: %s", exc)
            self._fh = None
        self._closed = True
        self.stats.health = ReaderHealth.CLOSED

    def reset(self, *, start_at_end: bool | None = None) -> None:
        """Restart reading from the beginning of the (possibly new) file.

        Used for reader restart and by tests.  Clears the partial buffer and the
        de-duplication state so a fresh file is read from scratch, without duplicating
        already-processed records of the *previous* generation.
        """
        self.close()
        self._closed = False
        self._fh = None
        self._buffer = b""
        self._offset = 0
        self._identity = None
        self._known_size = None
        self._last = None
        self._last_io_error = None
        if start_at_end is not None:
            self.config = type(self.config)(**{**self.config.__dict__, "start_at_end": start_at_end})
        self.stats = ReaderStats()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def last(self) -> StateEnvelope | None:
        """Most recently accepted frame, or None.  Never mutated in place."""
        return self._last

    @property
    def last_frame_id(self) -> int | None:
        return self.stats.last_frame_id

    # -------------------------------------------------------------------- reading

    def poll(self) -> list[StateEnvelope]:
        """Read whatever new complete records are available right now.

        Never blocks.  Returns the accepted frames in file order; malformed,
        duplicate or filtered records are counted in :attr:`stats` and omitted.
        """
        if self._closed:
            return []
        if not self._ensure_open():
            return []

        if not self._check_identity():
            return []

        chunk = self._read_chunk()
        if chunk:
            self._buffer += chunk

        complete, partial = self._split_complete(self._buffer)
        accepted, leftover = self._process(complete)
        # Bytes are never re-read: ``_offset`` always marks the file position just past
        # everything already pulled out of the file.  Anything deliberately left
        # unconsumed (batch budget reached) is re-attached ahead of the partial tail.
        if leftover:
            self._retain_partial(b"\n".join(leftover) + b"\n" + partial)
        else:
            self._retain_partial(partial)

        self._update_health()
        return accepted

    def read_latest(self) -> LatestRead:
        """Consume everything appended so far and return the newest frame, with a reason.

        This is the reader's latest-only mode, for a trainer that clocks itself on
        wall time instead of following the producer's frame grid.  The records
        between decisions are consumed without being parsed: they cannot become
        transitions (the skip *is* the decision interval), so parsing them is CPU
        spent on data the caller would discard.

        The contract of :meth:`poll` still holds for the one frame returned:

        * only a line terminated by a newline is parsed; a partial trailing record
          is retained for the next call;
        * duplicate, out-of-order and unusable policies are applied, so a re-read of
          the same frame is never returned as new;
        * ``signals`` come from the chosen record and are never merged in from the
          skipped ones.  The producer latches ``player_dead`` / ``boss_defeated``
          onto every later record, which is what makes skipping safe; a producer
          that emitted them as one-frame events would break this mode.

        The :class:`LatestStatus` says which of "no new data", "partial record",
        "unusable frame", "duplicate" and "out of order" produced a ``None`` frame.
        ``lines_skipped``/``bytes_read`` on the result are per call.
        """
        if self._closed:
            return LatestRead(None, LatestStatus.CLOSED)

        bytes_before = self.stats.bytes_read
        skipped_before = self.stats.lines_skipped

        def result(frame: StateEnvelope | None, status: LatestStatus) -> LatestRead:
            return LatestRead(
                frame=frame,
                status=status,
                lines_skipped=self.stats.lines_skipped - skipped_before,
                bytes_read=self.stats.bytes_read - bytes_before,
            )

        if not self._ensure_open():
            status = (
                LatestStatus.IO_ERROR
                if self.stats.health is ReaderHealth.IO_ERROR
                else LatestStatus.NO_FILE
            )
            return result(None, status)
        if not self._check_identity():
            return result(None, LatestStatus.NO_FILE)

        chunk = self._read_chunk()
        if chunk:
            self._buffer += chunk

        complete, partial = self._split_complete(self._buffer)
        retained = self._retain_partial(partial)
        if not complete:
            self._update_health()
            if not retained:
                return result(None, LatestStatus.OVERSIZED)
            if self._buffer:
                return result(None, LatestStatus.PARTIAL_ONLY)
            return result(None, LatestStatus.NO_NEW_DATA)

        chosen_index = -1
        empties = 0
        oversized = 0
        for index in range(len(complete) - 1, -1, -1):
            line = complete[index]
            if not line.strip():
                empties += 1
                continue
            if len(line) > self.config.max_line_bytes:
                self._drop_oversized(line)
                oversized += 1
                continue
            chosen_index = index
            break

        self.stats.empty_lines += empties
        self.stats.lines_skipped += empties

        if chosen_index < 0:
            self._update_health()
            return result(
                None, LatestStatus.OVERSIZED if oversized else LatestStatus.EMPTY
            )

        self.stats.lines_skipped += chosen_index
        envelope, status = self._process_line_status(complete[chosen_index])
        self._update_health()
        return result(envelope, status)

    def poll_until(
        self,
        *,
        want: int = 1,
        timeout_s: float,
        predicate: Callable[[StateEnvelope], bool] | None = None,
    ) -> tuple[list[StateEnvelope], bool]:
        """Poll until ``want`` matching frames arrive or ``timeout_s`` elapses.

        Returns ``(frames, timed_out)``.  Blocks, but never indefinitely: the deadline
        is checked against the injected clock, and the loop always terminates.  Used by
        live mode; replay and mock sources do not call it.
        """
        deadline = self._clock() + max(0.0, timeout_s)
        collected: list[StateEnvelope] = []
        while True:
            for frame in self.poll():
                if predicate is None or predicate(frame):
                    collected.append(frame)
            if len(collected) >= want:
                return collected, False
            if self._clock() >= deadline:
                return collected, True
            if self._closed:
                return collected, True
            self._sleep(min(self.config.poll_interval_s, max(0.0, deadline - self._clock())))

    def _ensure_open(self) -> bool:
        if self._fh is not None:
            return True
        try:
            handle = open(self.path, "rb")
        except FileNotFoundError:
            self.stats.health = ReaderHealth.NO_FILE
            self._last_io_error = "file not found"
            return False
        except OSError as exc:
            self.stats.io_errors += 1
            self.stats.health = ReaderHealth.IO_ERROR
            self._last_io_error = str(exc)
            LOG.warning("cannot open state source %s: %s", self.path, exc)
            return False

        self._fh = handle
        try:
            info = os.stat(self.path)
            self._identity = (info.st_dev, info.st_ino, info.st_ctime_ns)
            self._known_size = info.st_size
            if self.config.start_at_end:
                handle.seek(0, os.SEEK_END)
                self._offset = handle.tell()
            else:
                self._offset = 0
        except OSError:
            self._offset = 0
        self.stats.health = ReaderHealth.NO_DATA
        LOG.info("opened state source %s (start_at_end=%s)", self.path, self.config.start_at_end)
        return True

    def _check_identity(self) -> bool:
        """Detect truncation and file replacement.  Returns False if the file vanished."""
        try:
            info = os.stat(self.path)
        except FileNotFoundError:
            self._release_handle()
            self.stats.health = ReaderHealth.NO_FILE
            self._last_io_error = "file disappeared"
            return False
        except OSError as exc:
            self.stats.io_errors += 1
            self._last_io_error = str(exc)
            self._known_size = None  # size unknown; _read_chunk falls back to the cap
            return True  # keep trying with the existing handle

        self._known_size = info.st_size
        identity = (info.st_dev, info.st_ino, info.st_ctime_ns)
        replaced = self._identity is not None and identity != self._identity
        truncated = info.st_size < self._offset

        if replaced or truncated:
            reason = "replaced" if replaced else "truncated"
            # The producer clears its state file at every fight start, so in a reset-heavy
            # run a handled truncation is routine: the generation counter and the reader's
            # diagnostics carry it, and one INFO line per fight would drown the progress
            # output.  A replaced file means the game restarted underneath the reader,
            # which is worth saying once at INFO.
            log = LOG.info if replaced else LOG.debug
            log("state source %s: %s (size=%d offset=%d); restarting at 0",
                self.path, reason, info.st_size, self._offset)
            if replaced:
                self.stats.file_replacements += 1
            self.stats.truncations += 1
            self.stats.generation += 1
            self._offset = 0
            self._buffer = b""
            # frame_id restarts with the game process, so de-duplication state must be
            # cleared or every frame of the new session would look out of order.
            self.stats.last_frame_id = None
            self.stats.last_timestamp = None
            try:
                self._fh.seek(0)
            except OSError:
                self._release_handle()
                return self._ensure_open()
            self._identity = identity
            return True

        self._identity = identity
        return True

    def _read_chunk(self) -> bytes:
        assert self._fh is not None
        limit = self.config.max_total_bytes_per_poll
        if self._known_size is not None:
            available = self._known_size - self._offset
            if available <= 0:
                # Nothing was appended.  Do not seek and do not ask for the cap: a
                # buffered ``read(8_000_000)`` at EOF allocates an 8 MB buffer to return
                # zero bytes, which is measurable per instance per tick.
                return b""
            limit = min(limit, available)
        try:
            self._fh.seek(self._offset)
        except OSError as exc:
            self.stats.io_errors += 1
            self._last_io_error = str(exc)
            self._release_handle()
            return b""
        try:
            chunk = self._fh.read(limit)
        except OSError as exc:
            self.stats.io_errors += 1
            self._last_io_error = str(exc)
            return b""
        if chunk:
            self._offset += len(chunk)
            self.stats.bytes_read += len(chunk)
        return chunk

    @staticmethod
    def _split_complete(buffer: bytes) -> tuple[list[bytes], bytes]:
        """Split ``buffer`` into complete lines and the retained partial tail."""
        newline = buffer.rfind(b"\n")
        if newline < 0:
            return [], buffer
        return buffer[:newline].split(b"\n"), buffer[newline + 1:]

    def _process(self, lines: SequenceLike[bytes]) -> tuple[list[StateEnvelope], list[bytes]]:
        """Consume complete lines, returning accepted frames and any unconsumed tail."""
        accepted: list[StateEnvelope] = []
        consumed = 0
        budget = self.config.max_accepted_per_poll
        leftover: list[bytes] = []

        for index, line in enumerate(lines):
            if len(line) > self.config.max_line_bytes:
                self._drop_oversized(line)
                consumed += 1
                continue
            outcome = self._process_line(line)
            consumed += 1
            if outcome is not None:
                accepted.append(outcome)
                if len(accepted) >= budget:
                    leftover = list(lines[index + 1:])
                    break

        return accepted, leftover

    def _retain_partial(self, partial: bytes) -> bool:
        """Keep the unterminated tail, or drop it once it exceeds the documented cap.

        Returns True when the tail was retained, False when it was dropped.

        A tail longer than ``max_partial_buffer_bytes`` cannot become a valid record
        (``max_line_bytes`` is the same order), and retaining it would let a corrupt
        writer grow the buffer without bound.  Dropping it is reported, not silent;
        the next complete line will then start mid-record and be rejected as
        malformed, which is the honest outcome.
        """
        limit = self.config.max_partial_buffer_bytes
        if len(partial) <= limit:
            self._buffer = partial
            return True
        self.stats.oversized_lines += 1
        self.stats.records_rejected += 1
        self.stats.note_issue(
            Issue(
                "oversized_partial",
                f"unterminated tail of {len(partial)} bytes exceeds "
                f"max_partial_buffer_bytes",
                Severity.ERROR,
            )
        )
        LOG.warning(
            "dropping unterminated %d-byte tail from %s (max_partial_buffer_bytes=%d)",
            len(partial),
            self.path,
            limit,
        )
        self._buffer = b""
        return False

    def _drop_oversized(self, line: bytes) -> None:
        self.stats.lines_read += 1
        self.stats.oversized_lines += 1
        self.stats.records_rejected += 1
        self.stats.note_issue(
            Issue("oversized_line", f"line of {len(line)} bytes exceeds max_line_bytes",
                  Severity.ERROR)
        )
        LOG.warning("dropping oversized line (%d bytes) from %s", len(line), self.path)

    def _process_line(self, line: bytes) -> StateEnvelope | None:
        """Parse, validate and filter one complete line.  Returns an accepted frame or None."""
        envelope, _status = self._process_line_status(line)
        return envelope

    def _process_line_status(
        self, line: bytes
    ) -> tuple[StateEnvelope | None, LatestStatus]:
        """As :meth:`_process_line`, also naming why a line did not become a frame."""
        self.stats.lines_read += 1
        outcome = parse_line(line)
        if outcome.status == "empty":
            self.stats.empty_lines += 1
            return None, LatestStatus.EMPTY
        if outcome.status in (PARSE_BAD_JSON, PARSE_NOT_OBJECT):
            self.stats.malformed_records += 1
            self.stats.records_rejected += 1
            self.stats.note_issue(
                Issue("malformed_json", outcome.detail, Severity.WARNING)
            )
            LOG.debug("malformed record skipped: %s", outcome.detail)
            return None, LatestStatus.MALFORMED

        assert outcome.obj is not None
        result = validate_record(outcome.obj, max_entities_per_list=self._max_entities)
        for issue in result.issues:
            if issue.severity is not Severity.INFO:
                self.stats.note_issue(issue)

        state = result.state
        rejection = self._accept_frame_status(state.frame_id, state.timestamp)
        if rejection is not None:
            return None, rejection

        if not state.usable:
            # Kept out of the accepted stream: a frame without a player position
            # cannot be an observation, and treating it as one would be a lie.
            self.stats.unusable_frames += 1
            self.stats.records_rejected += 1
            self.stats.note_issue(
                Issue("unusable_frame",
                      "frame has no usable player block/position",
                      Severity.WARNING)
            )
            return None, LatestStatus.UNUSABLE

        envelope = StateEnvelope(
            canonical=state,
            raw=outcome.obj,
            ingest_time=self._clock(),
            generation=self.stats.generation,
            signals=result.signals,
        )
        self.stats.records_accepted += 1
        self.stats.last_frame_id = state.frame_id
        self.stats.last_timestamp = state.timestamp
        self.stats.last_accept_monotonic = envelope.ingest_time
        self._last = envelope
        return envelope, LatestStatus.FRAME

    def _accept_frame(self, frame_id: int | None, timestamp: float | None) -> bool:
        """Apply the duplicate and out-of-order policies."""
        return self._accept_frame_status(frame_id, timestamp) is None

    def _accept_frame_status(
        self, frame_id: int | None, timestamp: float | None
    ) -> LatestStatus | None:
        """The policy verdict for one frame: None when accepted, else the reason."""
        if frame_id is None:
            # No frame id: de-duplication is impossible, so the frame is accepted but
            # flagged.  Documented rather than silently treated as unique.
            self.stats.missing_frame_id += 1
            return None

        last = self.stats.last_frame_id
        if last is None:
            return None

        if frame_id == last:
            self.stats.duplicate_frames += 1
            if self.config.accept_duplicate_frames:
                return None
            self.stats.records_rejected += 1
            LOG.debug("duplicate frame_id %s dropped", frame_id)
            return LatestStatus.DUPLICATE

        if frame_id < last:
            self.stats.out_of_order_frames += 1
            policy = self.config.out_of_order_policy
            if policy is OutOfOrderPolicy.ACCEPT:
                return None
            if policy is OutOfOrderPolicy.ACCEPT_IF_NEWER_TIMESTAMP:
                last_ts = self.stats.last_timestamp
                if last_ts is None or (timestamp is not None and timestamp > last_ts):
                    return None
            self.stats.records_rejected += 1
            LOG.debug("out-of-order frame_id %s (last %s) dropped", frame_id, last)
            return LatestStatus.OUT_OF_ORDER

        return None

    # ------------------------------------------------------------------- health

    def data_age_s(self) -> float:
        """Seconds since the last accepted frame, or ``inf`` if there has never been one."""
        if self.stats.last_accept_monotonic is None:
            return float("inf")
        return max(0.0, self._clock() - self.stats.last_accept_monotonic)

    @property
    def is_stale(self) -> bool:
        return self.data_age_s() > self.config.stale_after_s

    def health(self) -> ReaderHealth:
        self._update_health()
        return self.stats.health

    def _update_health(self) -> None:
        if self._closed:
            self.stats.health = ReaderHealth.CLOSED
            return
        if self._fh is None:
            if self._last_io_error and self.stats.io_errors:
                self.stats.health = ReaderHealth.IO_ERROR
            else:
                self.stats.health = ReaderHealth.NO_FILE
            return
        if self.stats.last_accept_monotonic is None:
            self.stats.health = ReaderHealth.NO_DATA
            return
        if self.is_stale:
            self.stats.stale_polls += 1
            self.stats.health = ReaderHealth.STALE
            return
        self.stats.health = ReaderHealth.OK

    def _release_handle(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:  # pragma: no cover
                pass
            self._fh = None
        self._identity = None

    # ------------------------------------------------------------------ reporting

    def diagnostics(self) -> dict[str, Any]:
        """A structured snapshot for logging and ``info['reader']``."""
        return {
            "path": str(self.path),
            "age_s": self.data_age_s(),
            "stale": self.is_stale,
            "health": self.stats.health.value,
            "stats": self.stats.as_dict(),
        }

    def __enter__(self) -> "JsonlStateReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ``list`` would be clearer, but keeping a named alias documents the intent that only
# an already-materialised, bounded sequence is passed in.
SequenceLike = Iterable[bytes] | list[bytes]
