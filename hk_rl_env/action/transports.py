"""Transports: how a protocol message physically leaves Python.

The transport interface is deliberately tiny (``open``/``send``/``recv``/``close``) so
that the action client, the protocol and the environment never depend on a particular
IPC mechanism.

Four implementations ship here:

* :class:`MockTransport` -- fully in-memory and programmable.  Used by every automated
  test.  It can drop acks, fail sends, delay acks, and emit acks stamped with the wrong
  instance id, so the client's timeout, retry and isolation logic is exercised for real.
* :class:`NullTransport` -- accepts and discards.  This is what live mode uses when
  ``action_transport`` is ``null``: state is read for real, actions are not sent
  anywhere.  It is explicit, not a silent fallback.
* :class:`SocketTransport` -- a real transport: newline-delimited JSON over a local TCP
  socket.  The game-side receiver it talks to is the separate HKRLReceiver repository.  Its
  protocol layer is tested offline, and the pair has been run against Hollow Knight: movement,
  jump, attack, and the fight reset all work.
* :class:`NamedPipeTransport` -- a documented stub.  Windows named pipes are a plausible
  carrier for a future receiver, but implementing one without a receiver to talk to
  would be inventing an interface, so it raises immediately.

No transport here simulates keystrokes, and none touches a real game window.
"""

from __future__ import annotations

import abc
import logging
import socket
import time
from collections import deque
from typing import Any, Callable, Deque, Mapping, Sequence

from .protocol import (
    RESET_FIGHT_LIVE,
    RESET_PHASES,
    AckStatus,
    ActionAck,
    ErrorMessage,
    Message,
    MessageKind,
    ProtocolError,
    decode_message,
    encode_message,
)

__all__ = [
    "TransportError",
    "Transport",
    "MockTransport",
    "NullTransport",
    "SocketTransport",
    "NamedPipeTransport",
    "build_transport",
]

LOG = logging.getLogger("hk_rl_env.action.transports")


class TransportError(RuntimeError):
    """A transport-level failure: not connected, broken pipe, refused connection."""


class Transport(abc.ABC):
    """Carries encoded protocol messages in both directions."""

    name: str = "abstract"

    def open(self) -> None:  # noqa: B027 - the default is a valid no-op
        """Establish the channel.  Must fail fast rather than block."""

    @abc.abstractmethod
    def send(self, message: Message | Mapping[str, Any]) -> None:
        """Transmit one message.  Raises :class:`TransportError` on failure."""

    @abc.abstractmethod
    def recv(self, timeout_s: float = 0.0) -> Message | None:
        """Return the next inbound message, or None if none is available in time."""

    def close(self) -> None:  # noqa: B027 - the default is a valid no-op
        """Release the channel.  Idempotent."""

    @property
    def is_open(self) -> bool:
        return True

    def __enter__(self) -> "Transport":
        self.open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class MockTransport(Transport):
    """In-memory, programmable transport for tests and for mock mode.

    Parameters
    ----------
    ack_plan:
        Statuses to emit for each ``action`` message, in order.  Defaults to
        ``received -> accepted -> completed``.  A plan shorter than the message's ack
        needs simply emits fewer acks, which is how a lost/partial ack is simulated.
    drop_acks:
        Number of acknowledgments to discard before delivering any (simulates a lost
        ack and therefore a client-side timeout).
    fail_sends:
        Number of ``send`` calls that raise :class:`TransportError` before succeeding
        (simulates a broken channel and exercises retry logic).
    foreign_instance_id:
        When set, every ack is stamped with this instance id instead of the command's,
        so the client's cross-instance rejection path can be tested.
    latency_s:
        Delay before an ack becomes visible to ``recv``.  Measured on the injected
        clock; with the default clock this is real time.
    reset_plan:
        Statuses to emit for each ``reset`` message, in order.  The default is the shape a
        real receiver produces for a reset -- ``received -> accepted -> progress x4 ->
        completed`` -- so the multi-second lifecycle is exercised offline.
    progress_details:
        The ``detail`` of each ``reset`` progress ack, in order.  Defaults to
        :data:`~hk_rl_env.action.protocol.RESET_PHASES`, the receiver's real phase names.
    ack_frame_id:
        When set, every acknowledgment carries this ``frame_id``.  The real receiver stamps
        the game's frame counter, and the environment uses it to tell frames of the new
        fight from frames of the old one, so tests need to be able to provide it.
    """

    name = "mock"

    def __init__(
        self,
        *,
        ack_plan: Sequence[AckStatus] | None = None,
        drop_acks: int = 0,
        fail_sends: int = 0,
        foreign_instance_id: str | None = None,
        latency_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        error_on_action: str | None = None,
        reset_plan: Sequence[AckStatus] | None = None,
        progress_details: Sequence[str] | None = None,
        ack_frame_id: int | None = None,
    ) -> None:
        self.ack_plan: tuple[AckStatus, ...] = tuple(
            ack_plan
            if ack_plan is not None
            else (AckStatus.RECEIVED, AckStatus.ACCEPTED, AckStatus.COMPLETED)
        )
        self.reset_plan: tuple[AckStatus, ...] = tuple(
            reset_plan
            if reset_plan is not None
            else (
                AckStatus.RECEIVED,
                AckStatus.ACCEPTED,
                *[AckStatus.PROGRESS] * len(RESET_PHASES),
                AckStatus.COMPLETED,
            )
        )
        self.progress_details: tuple[str, ...] = tuple(
            progress_details if progress_details is not None else RESET_PHASES
        )
        self.drop_acks = int(drop_acks)
        self.fail_sends = int(fail_sends)
        self.foreign_instance_id = foreign_instance_id
        self.latency_s = float(latency_s)
        self.error_on_action = error_on_action
        self.ack_frame_id = ack_frame_id
        self._clock = clock
        self.sent: list[Message] = []
        self._inbox: Deque[tuple[float, Message]] = deque()
        self._opened = False
        self._closed = False
        self.dropped = 0

    # -------------------------------------------------------------- lifecycle
    def open(self) -> None:
        self._opened = True
        self._closed = False

    def close(self) -> None:
        self._closed = True
        self._inbox.clear()

    @property
    def is_open(self) -> bool:
        return self._opened and not self._closed

    # ------------------------------------------------------------- transport
    def send(self, message: Message | Mapping[str, Any]) -> None:
        if self._closed:
            raise TransportError("mock transport is closed")
        if self.fail_sends > 0:
            self.fail_sends -= 1
            raise TransportError("simulated send failure")
        self.sent.append(message)  # type: ignore[arg-type]
        kind = message.kind if isinstance(message, Message) else message.get("kind")
        if kind == MessageKind.ACTION.value or kind == MessageKind.ACTION:
            self._enqueue_acks(message, self.ack_plan)  # type: ignore[arg-type]
        elif kind == MessageKind.RESET.value or kind == MessageKind.RESET:
            # A reset reports the receiver's real phase names and its real readiness detail,
            # so `info['fight_reset']['phases']` is exercised offline rather than only live.
            self._enqueue_acks(
                message,  # type: ignore[arg-type]
                self.reset_plan,
                completed_detail=RESET_FIGHT_LIVE,
                progress_details=self.progress_details,
            )
        elif kind == MessageKind.CANCEL.value or kind == MessageKind.CANCEL:
            request_id = message.request_id if isinstance(message, Message) else message["request_id"]
            instance_id = message.instance_id if isinstance(message, Message) else message["instance_id"]
            session_id = (
                message.client_session_id
                if isinstance(message, Message)
                else message.get("client_session_id", "")
            )
            self._enqueue(
                ActionAck(instance_id=instance_id, client_session_id=session_id,
                          request_id=request_id, status=AckStatus.CANCELLED,
                          detail="cancelled")
            )

    def _enqueue_acks(
        self,
        message: Any,
        plan: Sequence[AckStatus],
        *,
        completed_detail: str | None = None,
        progress_details: Sequence[str] | None = None,
    ) -> None:
        instance_id = message.instance_id if isinstance(message, Message) else message["instance_id"]
        request_id = message.request_id if isinstance(message, Message) else message["request_id"]
        session_id = (
            message.client_session_id
            if isinstance(message, Message)
            else message.get("client_session_id", "")
        )
        if self.error_on_action is not None:
            self._enqueue(
                ErrorMessage(instance_id=instance_id, request_id=request_id,
                             code=self.error_on_action, detail="simulated receiver error")
            )
            return
        detail_index = 0
        for status in plan:
            if self.dropped < self.drop_acks:
                self.dropped += 1
                continue
            detail = f"mock {status.value}"
            if status is AckStatus.PROGRESS and progress_details:
                detail = progress_details[min(detail_index, len(progress_details) - 1)]
                detail_index += 1
            elif completed_detail is not None and status is AckStatus.COMPLETED:
                detail = completed_detail
            self._enqueue(
                ActionAck(
                    instance_id=self.foreign_instance_id or instance_id,
                    client_session_id=session_id,
                    request_id=request_id,
                    status=status,
                    detail=detail,
                    frame_id=self.ack_frame_id,
                )
            )

    def _enqueue(self, message: Message) -> None:
        self._inbox.append((self._clock() + self.latency_s, message))

    def inject(self, message: Message, *, delay_s: float = 0.0) -> None:
        """Push a message as if the game had sent it.  Test/mock hook."""
        self._inbox.append((self._clock() + delay_s, message))

    def recv(self, timeout_s: float = 0.0) -> Message | None:
        if self._closed or not self._inbox:
            return None
        ready_at, message = self._inbox[0]
        if self._clock() < ready_at:
            return None
        self._inbox.popleft()
        return message

    def pending_count(self) -> int:
        return len(self._inbox)


class NullTransport(Transport):
    """Accepts commands and discards them.

    Used by live mode when the environment should read real state but must not send
    anything anywhere (``action_transport: null``).  It is never selected as a fallback
    when another transport fails: :func:`build_transport` raises instead.
    """

    name = "null"

    def __init__(self) -> None:
        self.sent: list[Message] = []

    def send(self, message: Message | Mapping[str, Any]) -> None:
        self.sent.append(message)  # type: ignore[arg-type]

    def recv(self, timeout_s: float = 0.0) -> Message | None:
        return None


class SocketTransport(Transport):
    """Newline-delimited JSON over a local TCP socket.

    This is the *real* transport, and the protocol it speaks is fully specified in
    :mod:`hk_rl_env.action.protocol`.  The other end is the game-side receiver in the separate
    HKRLReceiver repository.  This class is unit-tested against a Python stand-in server, and
    the pair has been run against Hollow Knight: movement, jump, attack and the fight reset
    all work.

    ``endpoint`` is ``"host:port"``.
    """

    name = "socket"

    def __init__(
        self,
        endpoint: str,
        *,
        connect_timeout_s: float = 0.5,
        recv_buffer_bytes: int = 65536,
    ) -> None:
        self.endpoint = endpoint
        self.connect_timeout_s = connect_timeout_s
        self.recv_buffer_bytes = recv_buffer_bytes
        self._sock: socket.socket | None = None
        self._buffer = b""

    def open(self) -> None:
        if self._sock is not None:
            return
        host, _, port_text = self.endpoint.rpartition(":")
        if not host or not port_text.isdigit():
            raise TransportError(
                f"action endpoint {self.endpoint!r} must be 'host:port'"
            )
        try:
            sock = socket.create_connection((host, int(port_text)), timeout=self.connect_timeout_s)
        except OSError as exc:
            raise TransportError(
                f"cannot connect to action endpoint {self.endpoint!r}: {exc}"
            ) from exc
        sock.settimeout(0.0)
        self._sock = sock
        LOG.info("socket transport connected to %s", self.endpoint)

    def send(self, message: Message | Mapping[str, Any]) -> None:
        if self._sock is None:
            raise TransportError("socket transport is not open")
        payload = encode_message(message).encode("utf-8")
        try:
            self._sock.sendall(payload)
        except OSError as exc:
            raise TransportError(f"send failed: {exc}") from exc

    def _pop_line(self) -> Message | None:
        """Return the next complete buffered message, if any."""
        while True:
            newline = self._buffer.find(b"\n")
            if newline < 0:
                return None
            line = self._buffer[:newline]
            self._buffer = self._buffer[newline + 1:]
            if not line.strip():
                continue
            try:
                return decode_message(line)
            except ProtocolError as exc:
                LOG.warning("discarding malformed inbound message: %s", exc)

    def recv(self, timeout_s: float = 0.0) -> Message | None:
        if self._sock is None:
            return None
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            message = self._pop_line()
            if message is not None:
                return message

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # One non-blocking probe so a zero budget still drains whatever has
                # already arrived; then give up rather than blocking.
                self._sock.settimeout(0.0)
                try:
                    chunk = self._sock.recv(self.recv_buffer_bytes)
                except (socket.timeout, BlockingIOError):
                    return None
                except OSError as exc:
                    raise TransportError(f"receive failed: {exc}") from exc
                if not chunk:
                    return None
                self._buffer += chunk
                continue

            self._sock.settimeout(min(remaining, 0.05))
            try:
                chunk = self._sock.recv(self.recv_buffer_bytes)
            except (socket.timeout, BlockingIOError):
                continue
            except OSError as exc:
                raise TransportError(f"receive failed: {exc}") from exc
            if not chunk:
                raise TransportError("action endpoint closed the connection")
            self._buffer += chunk

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:  # pragma: no cover - defensive
                pass
            self._sock = None
        self._buffer = b""

    @property
    def is_open(self) -> bool:
        return self._sock is not None


class NamedPipeTransport(Transport):
    """Documented stub for a Windows named-pipe carrier.

    Named pipes are a reasonable way for a future Mod-side receiver to accept commands
    from Python.  Implementing one now would mean inventing the receiver's interface --
    the pipe name, handshake and lifecycle are all game-side decisions that no
    authorised source specifies -- so this class raises rather than pretending.
    """

    name = "named_pipe"

    def __init__(self, pipe_name: str) -> None:
        self.pipe_name = pipe_name

    def open(self) -> None:
        raise NotImplementedError(
            "NamedPipeTransport is a stub: no game-side named-pipe receiver exists. "
            "Implement the receiver first (see docs/action_protocol.md), then fill this "
            "in against its documented pipe name and handshake."
        )

    def send(self, message: Message | Mapping[str, Any]) -> None:  # pragma: no cover - unreachable
        raise NotImplementedError

    def recv(self, timeout_s: float = 0.0) -> Message | None:  # pragma: no cover - unreachable
        raise NotImplementedError


def build_transport(
    name: str,
    endpoint: str | None,
    *,
    mock_options: Mapping[str, Any] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Transport:
    """Construct a transport by name.

    Unknown names raise :class:`TransportError` -- the environment never silently
    substitutes a working-looking transport for one that is missing.
    """
    key = (name or "").strip().lower()
    if key == "mock":
        return MockTransport(clock=clock, **(dict(mock_options or {})))
    if key == "null":
        return NullTransport()
    if key == "socket":
        if not endpoint:
            raise TransportError("socket transport requires an action endpoint")
        return SocketTransport(endpoint)
    if key in ("named_pipe", "pipe"):
        if not endpoint:
            raise TransportError("named pipe transport requires a pipe name")
        return NamedPipeTransport(endpoint)
    raise TransportError(f"unknown action transport {name!r}")
