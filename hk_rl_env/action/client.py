"""The Python-side action client: transport-independent command lifecycle.

:class:`GameActionClient` owns the request-id counter, the per-command state machine,
retries, timeouts, cancellation and the per-instance routing guarantee.  It knows
nothing about Hollow Knight and nothing about sockets -- it holds a
:class:`~hk_rl_env.action.transports.Transport` and speaks
:mod:`hk_rl_env.action.protocol` through it.

Guarantees this class is responsible for
----------------------------------------
* **Unique request ids** per client, never reused, so an ack can never be matched to the
  wrong command.
* **A per-process session id** on every command: request ids restart at 1 in a new process,
  and the receiver de-duplicates on ``(session_id, request_id)``, so a restarted client
  neither inherits nor corrupts the previous process's results.
* **Duplicate-command protection**: re-sending an id that is already tracked returns the
  existing handle without re-transmitting, so a retry storm cannot double-apply an
  action.
* **No cross-instance routing**: an ack whose ``instance_id`` does not match this client
  is counted and discarded.  One instance can never consume another's acknowledgment.
* **Never blocks indefinitely**: every wait is bounded by the injected clock, and the
  caller can always cancel.
* **Distinguishable lifecycle stages**: created, transmitted, received, accepted,
  executed, observed.  Nothing reports "executed" merely because a message was sent.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ..config import ActionConfig
from .protocol import (
    ACK_TO_STAGE,
    STAGE_ORDER,
    TERMINAL_STAGES,
    AckStatus,
    ActionAck,
    ActionCommand,
    CancelCommand,
    CommandStage,
    ErrorMessage,
    Message,
    MessageKind,
    ReleaseCommand,
    ResetCommand,
)
from .transports import Transport, TransportError

__all__ = ["CommandHandle", "ActionClientStats", "GameActionClient", "ActionClientError"]

LOG = logging.getLogger("hk_rl_env.action.client")


class ActionClientError(RuntimeError):
    """Raised for client-level misuse (e.g. sending before ``open``)."""


@dataclass
class CommandHandle:
    """The tracked state of one command."""

    instance_id: str
    request_id: int
    action: tuple[int, ...]
    buttons: tuple[str, ...]
    inputs: tuple[str, ...]
    #: Which protocol message this handle tracks.  ``action`` is the common case; a
    #: ``reset`` carries no buttons at all, so this is what tells the two apart.
    kind: MessageKind = MessageKind.ACTION
    stage: CommandStage = CommandStage.CREATED
    created_at: float = 0.0
    transmitted_at: float | None = None
    finished_at: float | None = None
    attempts: int = 0
    acks: list[ActionAck] = field(default_factory=list)
    timed_out: bool = False
    error: str | None = None
    #: Frame id of the observation the action was chosen from (set by the environment).
    observation_frame_id: int | None = None
    #: Frame id of the first observation seen after the command was accepted.
    observed_frame_id: int | None = None

    @property
    def terminal(self) -> bool:
        return self.stage in TERMINAL_STAGES

    @property
    def cancellable(self) -> bool:
        """True while the game side could still be holding this action's buttons.

        Once the command has completed execution (or been observed) there is nothing
        left to cancel, so cancellation is refused rather than sent as a no-op.
        """
        return self.stage in (
            CommandStage.CREATED,
            CommandStage.TRANSMITTED,
            CommandStage.RECEIVED,
            CommandStage.ACCEPTED,
        )

    @property
    def accepted(self) -> bool:
        return STAGE_ORDER.get(self.stage, -1) >= STAGE_ORDER[CommandStage.ACCEPTED]

    @property
    def last_status(self) -> AckStatus | None:
        return self.acks[-1].status if self.acks else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "request_id": self.request_id,
            "kind": self.kind.value,
            "action": list(self.action),
            "buttons": list(self.buttons),
            "stage": self.stage.value,
            "attempts": self.attempts,
            "timed_out": self.timed_out,
            "error": self.error,
            "statuses": [ack.status.value for ack in self.acks],
            "observation_frame_id": self.observation_frame_id,
            "observed_frame_id": self.observed_frame_id,
        }


@dataclass
class ActionClientStats:
    """Counters describing everything the client has done."""

    commands_created: int = 0
    commands_transmitted: int = 0
    acks_received: int = 0
    commands_received: int = 0
    commands_accepted: int = 0
    commands_progress: int = 0
    commands_executed: int = 0
    commands_observed: int = 0
    commands_rejected: int = 0
    commands_failed: int = 0
    commands_cancelled: int = 0
    command_timeouts: int = 0
    retries: int = 0
    send_failures: int = 0
    duplicate_commands: int = 0
    foreign_acks: int = 0
    #: Acks for this instance stamped with a different ``client_session_id``.
    foreign_session_acks: int = 0
    unmatched_acks: int = 0
    protocol_errors: int = 0
    releases: int = 0
    resets: int = 0

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class GameActionClient:
    """Sends validated action commands and tracks their acknowledgments."""

    def __init__(
        self,
        instance_id: str,
        transport: Transport,
        config: ActionConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval_s: float = 0.002,
        session_id: str | None = None,
    ) -> None:
        if not instance_id:
            raise ActionClientError("instance_id must be non-empty")
        if session_id is not None and not session_id:
            raise ActionClientError("session_id must be non-empty when given")
        self.instance_id = instance_id
        #: This client process's request namespace.  Request ids restart at 1 in a new
        #: process; the receiver de-duplicates on ``(session_id, request_id)``, so a new
        #: session can reuse an id without inheriting the previous session's result.
        self.session_id = session_id or uuid.uuid4().hex
        self.transport = transport
        self.config = config or ActionConfig()
        self._clock = clock
        self._sleep = sleep
        self._poll_interval_s = poll_interval_s

        self.stats = ActionClientStats()
        self._lock = threading.RLock()
        self._next_request_id = 1
        self._handles: dict[int, CommandHandle] = {}
        self._opened = False
        self._closed = False

    # -------------------------------------------------------------- lifecycle
    def open(self) -> None:
        if self._opened:
            return
        self.transport.open()
        self._opened = True
        LOG.debug("action client for %s opened on %s", self.instance_id, self.transport.name)

    def close(self) -> None:
        """Release held buttons (best effort) and close the transport.  Idempotent."""
        if self._closed:
            return
        if self._opened:
            try:
                self.release_all(reason="client_close")
            except (TransportError, ActionClientError) as exc:
                LOG.debug("release on close failed: %s", exc)
        self._closed = True
        self.transport.close()

    @property
    def is_open(self) -> bool:
        return self._opened and not self._closed

    # ------------------------------------------------------------------ sending
    def next_request_id(self) -> int:
        with self._lock:
            request_id = self._next_request_id
            self._next_request_id += 1
            return request_id

    def _begin(
        self,
        kind: MessageKind,
        *,
        action: Sequence[int] = (),
        buttons: Sequence[str] = (),
        inputs: Sequence[str] = (),
        request_id: int | None = None,
        observation_frame_id: int | None = None,
    ) -> tuple[CommandHandle, bool]:
        """Reserve a handle for one command.

        Returns ``(handle, duplicate)``.  When ``duplicate`` is True the request id was
        already tracked: the existing handle is returned and the caller must **not**
        transmit anything.  That is what makes a retry idempotent.
        """
        if self._closed:
            raise ActionClientError("action client is closed")
        if not self._opened:
            self.open()

        with self._lock:
            if request_id is None:
                request_id = self.next_request_id()
            elif request_id in self._handles:
                self.stats.duplicate_commands += 1
                LOG.debug("request_id %s already tracked; returning existing handle", request_id)
                return self._handles[request_id], True
            elif request_id >= self._next_request_id:
                # Keep the counter ahead of any caller-supplied id so generated ids can
                # never collide with one a caller chose.
                self._next_request_id = request_id + 1

            handle = CommandHandle(
                instance_id=self.instance_id,
                request_id=request_id,
                kind=kind,
                action=tuple(action),
                buttons=tuple(buttons),
                inputs=tuple(inputs),
                created_at=self._clock(),
                observation_frame_id=observation_frame_id,
            )
            self._handles[request_id] = handle
            self.stats.commands_created += 1
            return handle, False

    def send_action(
        self,
        action: Sequence[int],
        buttons: Sequence[str],
        *,
        inputs: Sequence[str] = (),
        request_id: int | None = None,
        observation_frame_id: int | None = None,
    ) -> CommandHandle:
        """Transmit one action command and return its handle.

        ``action`` is the raw binary vector; ``buttons``/``inputs`` are its derived token
        and game-side-input names.  The vector is the **complete desired button state**: a
        set bit means "hold", a clear bit means "release", and the state persists until a
        later command replaces it -- there is no duration.

        Re-using a ``request_id`` that is already tracked is idempotent: the existing handle
        is returned and nothing is transmitted again.  This is what makes the retry path safe.
        """
        handle, duplicate = self._begin(
            MessageKind.ACTION,
            action=action,
            buttons=buttons,
            inputs=inputs,
            request_id=request_id,
            observation_frame_id=observation_frame_id,
        )
        if duplicate:
            return handle

        command = ActionCommand(
            instance_id=self.instance_id,
            client_session_id=self.session_id,
            request_id=handle.request_id,
            action=tuple(action),
            buttons=tuple(buttons),
            inputs=tuple(inputs),
            client_ts=self._clock(),
        )
        self._transmit(handle, command)
        return handle

    def send_reset(
        self,
        scene: str,
        *,
        level: int = 0,
        timeout_ms: int = 20000,
        request_id: int | None = None,
    ) -> CommandHandle:
        """Transmit one reset command: start ``scene``, reloading its arena in place.

        A reset is not an action -- it carries no buttons.  It loads the named arena from
        wherever the knight is (including the arena it is already standing in) and ends the
        fight in progress only when the game is already returning from a death.  It
        completes only when the receiver reports the new fight live; use
        :meth:`wait_for_reset`, which understands that, rather than :meth:`receive_ack`.

        Like :meth:`send_action`, re-using a tracked ``request_id`` returns the existing
        handle without re-transmitting.
        """
        if not scene:
            raise ActionClientError("reset requires a non-empty scene name")
        if level < 0:
            raise ActionClientError(f"reset level must be >= 0, got {level}")
        if timeout_ms <= 0:
            raise ActionClientError(f"reset timeout_ms must be > 0, got {timeout_ms}")

        handle, duplicate = self._begin(MessageKind.RESET, request_id=request_id)
        if duplicate:
            return handle

        command = ResetCommand(
            instance_id=self.instance_id,
            client_session_id=self.session_id,
            request_id=handle.request_id,
            scene=scene,
            level=int(level),
            timeout_ms=int(timeout_ms),
            client_ts=self._clock(),
        )
        self._transmit(handle, command)
        if handle.stage is not CommandStage.FAILED:
            self.stats.resets += 1
        return handle

    def _transmit(self, handle: CommandHandle, command: ActionCommand) -> None:
        """Send with retries.  Records failures without raising to the caller."""
        attempts_allowed = 1 + max(0, self.config.max_retries)
        last_error: str | None = None
        for attempt in range(attempts_allowed):
            handle.attempts += 1
            try:
                self.transport.send(command)
            except TransportError as exc:
                last_error = str(exc)
                self.stats.send_failures += 1
                LOG.warning("send attempt %d/%d for request %s failed: %s",
                            attempt + 1, attempts_allowed, handle.request_id, exc)
                if attempt + 1 < attempts_allowed:
                    self.stats.retries += 1
                    self._sleep(self.config.retry_backoff_s)
                continue
            handle.stage = CommandStage.TRANSMITTED
            handle.transmitted_at = self._clock()
            handle.error = None
            self.stats.commands_transmitted += 1
            return

        handle.stage = CommandStage.FAILED
        handle.error = last_error or "send failed"
        handle.finished_at = self._clock()
        self.stats.commands_failed += 1

    # ------------------------------------------------------------- acknowledgments
    def pump(self) -> list[ActionAck]:
        """Drain every currently available inbound message and route it.

        Returns the acknowledgments that matched this instance.  Foreign or unmatched
        messages are counted and dropped.
        """
        routed: list[ActionAck] = []
        while True:
            try:
                message: Message | None = self.transport.recv(0.0)
            except TransportError as exc:
                LOG.warning("receive failed on %s: %s", self.instance_id, exc)
                self.stats.protocol_errors += 1
                break
            if message is None:
                break
            ack = self._route(message)
            if ack is not None:
                routed.append(ack)
        return routed

    def _route(self, message: Message) -> ActionAck | None:
        if isinstance(message, ErrorMessage):
            with self._lock:
                if message.instance_id != self.instance_id:
                    self.stats.foreign_acks += 1
                    return None
                handle = self._handles.get(message.request_id) if message.request_id else None
                if handle is not None and not handle.terminal:
                    handle.stage = CommandStage.FAILED
                    handle.error = f"{message.code}: {message.detail}"
                    handle.finished_at = self._clock()
                    self.stats.commands_failed += 1
            return None

        if not isinstance(message, ActionAck):
            # Anything else inbound (a stray command, a ping) is not ours to act on.
            self.stats.protocol_errors += 1
            return None

        with self._lock:
            self.stats.acks_received += 1
            if message.instance_id != self.instance_id:
                self.stats.foreign_acks += 1
                LOG.warning(
                    "discarding ack for request %s stamped with instance %r (this client is %r)",
                    message.request_id, message.instance_id, self.instance_id,
                )
                return None
            if message.client_session_id and message.client_session_id != self.session_id:
                # An ack from another client session can never describe this session's
                # request, even when the request id happens to match.  A decoded ack always
                # carries a session; an empty one is only possible for a locally constructed
                # test ack.
                self.stats.foreign_session_acks += 1
                LOG.warning(
                    "discarding ack for request %s from session %r (this client is %r)",
                    message.request_id, message.client_session_id, self.session_id,
                )
                return None
            handle = self._handles.get(message.request_id)
            if handle is None:
                self.stats.unmatched_acks += 1
                return None
            self._advance(handle, message)
            return message

    def _advance(self, handle: CommandHandle, ack: ActionAck) -> None:
        """Apply an ack to a handle, keeping the main chain monotonic."""
        handle.acks.append(ack)
        target = ACK_TO_STAGE[ack.status]

        if ack.status is AckStatus.RECEIVED:
            self.stats.commands_received += 1
        elif ack.status is AckStatus.ACCEPTED:
            self.stats.commands_accepted += 1
        elif ack.status is AckStatus.PROGRESS:
            self.stats.commands_progress += 1
        elif ack.status is AckStatus.COMPLETED:
            self.stats.commands_executed += 1
        elif ack.status is AckStatus.REJECTED:
            self.stats.commands_rejected += 1
        elif ack.status is AckStatus.CANCELLED:
            self.stats.commands_cancelled += 1
        elif ack.status is AckStatus.ERROR:
            self.stats.commands_failed += 1

        if target in TERMINAL_STAGES:
            handle.stage = target
            handle.finished_at = self._clock()
            if ack.status is AckStatus.REJECTED:
                handle.error = ack.detail or "rejected"
            return

        current_rank = STAGE_ORDER.get(handle.stage, -1)
        if STAGE_ORDER[target] > current_rank:
            handle.stage = target

    def receive_ack(self, request_id: int, timeout: float | None = None) -> ActionAck | None:
        """Wait for the next acknowledgment of ``request_id``.

        Returns the newest ack seen, or None if none arrived within ``timeout`` (default
        ``ActionConfig.ack_timeout_s``).  A timeout is recorded on the handle the first
        time it happens; the caller decides what to do about it.
        """
        with self._lock:
            handle = self._handles.get(request_id)
        if handle is None:
            return None
        before = len(handle.acks)
        if handle.terminal:
            return handle.acks[-1] if handle.acks else None

        budget = self.config.ack_timeout_s if timeout is None else timeout
        deadline = self._clock() + max(0.0, budget)
        while True:
            self.pump()
            if len(handle.acks) > before or handle.terminal:
                return handle.acks[-1] if handle.acks else None
            if self._clock() >= deadline:
                if not handle.acks and not handle.timed_out:
                    handle.timed_out = True
                    self.stats.command_timeouts += 1
                    LOG.warning("request %s not acknowledged within %.3fs", request_id, budget)
                return None
            self._sleep(self._poll_interval_s)

    def wait_for_stage(
        self, request_id: int, stage: CommandStage, timeout: float | None = None
    ) -> bool:
        """Block until the handle reaches at least ``stage``, or the budget expires."""
        with self._lock:
            handle = self._handles.get(request_id)
        if handle is None:
            return False
        target_rank = STAGE_ORDER[stage]
        budget = self.config.ack_timeout_s if timeout is None else timeout
        deadline = self._clock() + max(0.0, budget)
        while True:
            self.pump()
            if handle.terminal and STAGE_ORDER.get(handle.stage, -1) < target_rank:
                return False
            if STAGE_ORDER.get(handle.stage, -1) >= target_rank:
                return True
            if self._clock() >= deadline:
                return False
            self._sleep(self._poll_interval_s)

    def wait_for_reset(self, request_id: int, timeout: float | None = None) -> tuple[bool, str]:
        """Wait for a reset to finish, and say why it ended either way.

        Returns ``(ok, detail)``.  ``ok`` is True only when the handle reached
        ``executed``/``observed`` -- i.e. the receiver reported the new fight live.  It is
        never True because a message was sent, and never True for a timeout.

        ``detail`` is the last ack's detail, which for a reset is the phase name that was
        reached (``"fight_live"`` on success) or the failure code.  On a timeout with no
        acks at all it is ``"timeout"``.
        """
        handle = self.handle(request_id)
        if handle is None:
            return False, "unknown_request"

        if self.wait_for_stage(request_id, CommandStage.EXECUTED, timeout=timeout):
            return True, handle.acks[-1].detail if handle.acks else ""

        # A reset that ran out of budget is a timeout, not a rejection: record it so the
        # caller can tell "the game is slow" from "the game refused".
        if not handle.terminal and not handle.timed_out:
            handle.timed_out = True
            self.stats.command_timeouts += 1
            LOG.warning("reset %s did not complete within its budget", request_id)

        detail = handle.acks[-1].detail if handle.acks else ""
        return False, detail or handle.error or "timeout"

    def mark_observed(self, request_id: int, frame_id: int | None) -> bool:
        """Record that a *newer* observation has been seen for this command.

        Called by the environment after it has actually read a fresh frame; this is what
        promotes a handle to ``observed``.  The game never asserts this stage.
        """
        with self._lock:
            handle = self._handles.get(request_id)
            if handle is None or handle.terminal and handle.stage is not CommandStage.EXECUTED:
                return False
            if STAGE_ORDER.get(handle.stage, -1) < STAGE_ORDER[CommandStage.ACCEPTED]:
                return False
            handle.observed_frame_id = frame_id
            handle.stage = CommandStage.OBSERVED
            handle.finished_at = self._clock()
            self.stats.commands_observed += 1
            return True

    # ------------------------------------------------------------- cancellation
    def cancel(self, request_id: int, reason: str = "") -> bool:
        """Ask the game side to abandon a command and release its buttons."""
        with self._lock:
            handle = self._handles.get(request_id)
            if handle is None or not handle.cancellable:
                return False
            command = CancelCommand(
                instance_id=self.instance_id,
                client_session_id=self.session_id,
                request_id=request_id,
                reason=reason,
                client_ts=self._clock(),
            )
            try:
                self.transport.send(command)
            except TransportError as exc:
                handle.error = f"cancel failed: {exc}"
                self.stats.send_failures += 1
                return False
            handle.stage = CommandStage.CANCELLED
            handle.finished_at = self._clock()
            self.stats.commands_cancelled += 1
            return True

    def release_all(self, reason: str = "") -> bool:
        """Release every button the game side is holding."""
        if not self._opened:
            return False
        command = ReleaseCommand(
            instance_id=self.instance_id,
            client_session_id=self.session_id,
            reason=reason,
            client_ts=self._clock(),
        )
        try:
            self.transport.send(command)
        except TransportError as exc:
            self.stats.send_failures += 1
            LOG.warning("release_all failed for %s: %s", self.instance_id, exc)
            return False
        self.stats.releases += 1
        return True

    # ------------------------------------------------------------------ queries
    def handle(self, request_id: int) -> CommandHandle | None:
        with self._lock:
            return self._handles.get(request_id)

    def last_handle(self) -> CommandHandle | None:
        with self._lock:
            if not self._handles:
                return None
            return self._handles[max(self._handles)]

    def stage_of(self, request_id: int) -> CommandStage | None:
        handle = self.handle(request_id)
        return handle.stage if handle is not None else None

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "instance_id": self.instance_id,
                "client_session_id": self.session_id,
                "transport": self.transport.name,
                "endpoint": getattr(self.transport, "endpoint", None),
                "open": self.is_open,
                "tracked_commands": len(self._handles),
                "next_request_id": self._next_request_id,
                "stats": self.stats.as_dict(),
                "last_command": None if self.last_handle() is None else self.last_handle().as_dict(),
            }
