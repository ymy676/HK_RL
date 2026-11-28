"""Explicit wire protocol for direct game-side action communication.

Framing is newline-delimited JSON: one message per line, UTF-8, no embedded newlines.
That is the same shape as the state channel the mod already writes, so a future
game-side receiver can reuse the same parsing approach in either direction.

Message kinds
-------------
``action``   Python -> game: set the held button state.
``cancel``   Python -> game: stop the action with this request id, release its buttons.
``release``  Python -> game: release every held button (used on episode end and close).
``reset``    Python -> game: abandon the current boss fight and start a fresh one.
``ping``     Python -> game: liveness check.
``ack``      game -> Python: the status of one request.
``error``    game -> Python: a request could not be handled.

Client session
--------------
Every client-to-game message carries ``client_session_id``, generated once per Python
client process.  Request ids are unique only within a session, so the receiver
de-duplicates on ``(client_session_id, request_id)``: a restarted process may begin again
at request id 1 without being mistaken for a retransmission, while a retry inside one
session stays idempotent.  Acknowledgements echo the session id.

Lifecycle
---------
A command moves through :class:`CommandStage`.  The stages are distinct because the
phase contract requires them to be distinguishable, and requires that "transmitted" is
never reported as "executed":

``created`` -> ``transmitted`` -> ``received`` -> ``accepted`` -> ``executed`` ->
``observed``

``observed`` is reached only when the environment has actually seen a *newer* frame
after the command was accepted; it is the environment's own conclusion, never something
the game asserts.  ``rejected``, ``failed``, ``timed_out`` and ``cancelled`` are
terminal and off the main chain.

A ``reset`` is a long operation -- it ends a fight, changes scene and starts another --
so the game reports its intermediate phases as :attr:`AckStatus.PROGRESS` acks carrying
the phase name in ``detail``.  ``progress`` maps to the ``accepted`` stage: it is a
refinement of "the command was accepted", never a claim that anything ran.  The command
completes only when the new fight is genuinely live.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from .spec import ACTION_DIM

__all__ = [
    "PROTOCOL_VERSION",
    "MessageKind",
    "AckStatus",
    "CommandStage",
    "STAGE_ORDER",
    "TERMINAL_STAGES",
    "ACK_TO_STAGE",
    "ProtocolError",
    "ActionCommand",
    "CancelCommand",
    "ReleaseCommand",
    "ResetCommand",
    "PingMessage",
    "ActionAck",
    "ErrorMessage",
    "Message",
    "RESET_PHASES",
    "RESET_FIGHT_LIVE",
    "encode_message",
    "decode_message",
]

#: Bumped whenever the message layout changes incompatibly.  A receiver must reject a
#: message whose version it does not implement rather than guessing at the fields.
#: Version 2 replaced the discrete ``action_id``/``action_name`` pair with the raw
#: length-8 binary ``action`` vector.  Version 3 replaced the timed command
#: (``duration_s``) with level-based button state: a set bit means "hold this button until
#: a later command clears it".  Version 4 added the ``reset`` kind (abandon the current
#: boss fight and start another) and the ``progress`` acknowledgment status, which a
#: long-running reset uses to report its phases.  Version 5 added
#: ``client_session_id`` to every client-to-game message (and echoes it on
#: acknowledgements): the receiver's request-id de-duplication is keyed by
#: ``(client_session_id, request_id)``, so a restarted Python process may begin
#: again at request id 1 without colliding with requests cached from the previous
#: process.  Version 6 added the ninth action slot, the ``noop`` mask (the eight key bits
#: keep their indices; ``action`` is now length 9).
PROTOCOL_VERSION = 6


class MessageKind(str, Enum):
    ACTION = "action"
    CANCEL = "cancel"
    RELEASE = "release"
    RESET = "reset"
    PING = "ping"
    ACK = "ack"
    ERROR = "error"


class AckStatus(str, Enum):
    """Statuses a game-side receiver can report."""

    #: The command arrived.
    RECEIVED = "received"
    #: The command was validated and will be applied.
    ACCEPTED = "accepted"
    #: A long-running command advanced to another phase; ``detail`` names it.  Not a claim
    #: of completion -- it refines "accepted" and is only ever sent by ``reset``.
    PROGRESS = "progress"
    #: The command was refused (unknown action, unsafe state, ...).
    REJECTED = "rejected"
    #: The command ran to completion.
    COMPLETED = "completed"
    #: The command was cancelled before completion.
    CANCELLED = "cancelled"
    #: The receiver hit an error handling the command.
    ERROR = "error"


class CommandStage(str, Enum):
    """Where a command is in its lifecycle, from the environment's point of view."""

    CREATED = "created"
    TRANSMITTED = "transmitted"
    RECEIVED = "received"
    ACCEPTED = "accepted"
    EXECUTED = "executed"
    OBSERVED = "observed"
    REJECTED = "rejected"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


#: Ordering of the on-chain stages.  Terminal off-chain stages are absent on purpose.
STAGE_ORDER: dict[CommandStage, int] = {
    CommandStage.CREATED: 0,
    CommandStage.TRANSMITTED: 1,
    CommandStage.RECEIVED: 2,
    CommandStage.ACCEPTED: 3,
    CommandStage.EXECUTED: 4,
    CommandStage.OBSERVED: 5,
}

TERMINAL_STAGES: frozenset[CommandStage] = frozenset(
    {
        CommandStage.OBSERVED,
        CommandStage.REJECTED,
        CommandStage.FAILED,
        CommandStage.TIMED_OUT,
        CommandStage.CANCELLED,
    }
)

#: Which stage an acknowledgment advances the command to.
ACK_TO_STAGE: dict[AckStatus, CommandStage] = {
    AckStatus.RECEIVED: CommandStage.RECEIVED,
    AckStatus.ACCEPTED: CommandStage.ACCEPTED,
    # A phase update is a refinement of "accepted": the game is working on it, nothing has
    # completed.  Mapping it to ACCEPTED keeps the stage chain monotonic, so an out-of-order
    # progress ack can never move a handle forwards past where it really is.
    AckStatus.PROGRESS: CommandStage.ACCEPTED,
    AckStatus.COMPLETED: CommandStage.EXECUTED,
    AckStatus.REJECTED: CommandStage.REJECTED,
    AckStatus.CANCELLED: CommandStage.CANCELLED,
    AckStatus.ERROR: CommandStage.FAILED,
}


#: The phases a ``reset`` reports through :attr:`AckStatus.PROGRESS` acks, in order, as the
#: ``detail`` of each one.  Mirrors ``ResetPhases`` in the receiver's ``Protocol.cs``:
#: both ends have to name the same phases, because the environment reports this trail in
#: ``info`` and a mismatch would only show up as an unhelpful string at 3am.
#:
#: ``abandoning`` and ``workshop_ready`` belong to the return road only (the statue data is
#: not known yet, or the game is already returning from a death).  The normal reset reports
#: ``releasing -> entering`` and loads the requested arena directly; a skipped phase is not
#: a failure, and no phase is ever reported for work that did not happen.
RESET_PHASES: tuple[str, ...] = (
    #: Every held button has been released.
    "releasing",
    #: The boss fight in progress is being ended (return to GG_Workshop).
    "abandoning",
    #: Back in GG_Workshop, with the knight able to move again.
    "workshop_ready",
    #: The target arena is being loaded.
    "entering",
)

#: The ``detail`` of the ``completed`` ack: the new fight is live.  It is not one of
#: :data:`RESET_PHASES` -- reaching it means the reset is *finished*, not that it advanced.
RESET_FIGHT_LIVE: str = "fight_live"


class ProtocolError(ValueError):
    """A message was malformed, of the wrong version, or of an unknown kind."""


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise ProtocolError(detail)


def _require_str(obj: Mapping[str, Any], key: str, where: str, *, allow_empty: bool = False) -> str:
    value = obj.get(key)
    _require(isinstance(value, str), f"{where}.{key} must be a string, got {type(value).__name__}")
    if not allow_empty:
        _require(bool(value), f"{where}.{key} must not be empty")
    return value  # type: ignore[return-value]


def _require_int(obj: Mapping[str, Any], key: str, where: str, *, minimum: int | None = None) -> int:
    value = obj.get(key)
    _require(
        isinstance(value, int) and not isinstance(value, bool),
        f"{where}.{key} must be an integer, got {type(value).__name__}",
    )
    if minimum is not None:
        _require(value >= minimum, f"{where}.{key} must be >= {minimum}, got {value}")
    return value  # type: ignore[return-value]


def _optional_float(obj: Mapping[str, Any], key: str, where: str) -> float | None:
    value = obj.get(key)
    if value is None:
        return None
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{where}.{key} must be a number, got {type(value).__name__}",
    )
    number = float(value)
    _require(math.isfinite(number), f"{where}.{key} must be finite")
    return number


def _require_str_list(obj: Mapping[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = obj.get(key, ())
    _require(
        isinstance(value, (list, tuple)),
        f"{where}.{key} must be a list of strings, got {type(value).__name__}",
    )
    for item in value:
        _require(isinstance(item, str), f"{where}.{key} entries must be strings")
    return tuple(value)


def _require_binary_vector(
    obj: Mapping[str, Any], key: str, where: str, *, length: int
) -> tuple[int, ...]:
    value = obj.get(key)
    _require(
        isinstance(value, (list, tuple)),
        f"{where}.{key} must be a list of 0/1, got {type(value).__name__}",
    )
    _require(
        len(value) == length,
        f"{where}.{key} must have {length} entries, got {len(value)}",
    )
    out: list[int] = []
    for index, item in enumerate(value):
        _require(
            isinstance(item, int) and not isinstance(item, bool) and item in (0, 1),
            f"{where}.{key}[{index}] must be 0 or 1",
        )
        out.append(int(item))
    return tuple(out)


def _check_envelope(obj: Any, where: str) -> MessageKind:
    _require(isinstance(obj, Mapping), f"{where} must be a JSON object")
    kind_raw = obj.get("kind")
    _require(isinstance(kind_raw, str), f"{where}.kind must be a string")
    try:
        kind = MessageKind(kind_raw)
    except ValueError as exc:
        raise ProtocolError(f"{where}.kind {kind_raw!r} is not a known message kind") from exc
    version = obj.get("version")
    _require(
        isinstance(version, int) and not isinstance(version, bool),
        f"{where}.version must be an integer",
    )
    _require(
        version == PROTOCOL_VERSION,
        f"{where}.version {version} is not supported (expected {PROTOCOL_VERSION})",
    )
    return kind


@dataclass(frozen=True)
class ActionCommand:
    """Python -> game: set the held button state to ``buttons`` on ``instance_id``.

    A set bit means "hold this button"; a clear bit means "release it".  The state persists
    until a later ``action`` replaces it or a ``release`` clears it -- there is no duration.

    ``action`` is the raw length-:data:`~hk_rl_env.action.spec.ACTION_DIM` binary vector
    the caller chose; ``buttons``/``inputs`` are its derived token and game-side-input
    names, carried for legibility so a receiver can log or route without re-deriving
    them.  ``buttons`` is the authority -- a receiver that ignores ``action`` and applies
    ``inputs`` still behaves correctly.
    """

    instance_id: str
    request_id: int
    action: tuple[int, ...]
    client_ts: float
    buttons: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    kind: MessageKind = MessageKind.ACTION
    version: int = PROTOCOL_VERSION
    #: Identifies this client process/session.  Request ids are unique only within a
    #: session, so the receiver identifies a request by
    #: ``(client_session_id, request_id)``.
    client_session_id: str = ""

    def __post_init__(self) -> None:
        if not self.client_session_id:
            raise ProtocolError("action.client_session_id must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "version": self.version,
            "instance_id": self.instance_id,
            "client_session_id": self.client_session_id,
            "request_id": self.request_id,
            "action": list(self.action),
            "buttons": list(self.buttons),
            "inputs": list(self.inputs),
            "client_ts": self.client_ts,
        }

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "ActionCommand":
        _check_envelope(obj, "action")
        return cls(
            instance_id=_require_str(obj, "instance_id", "action"),
            client_session_id=_require_str(obj, "client_session_id", "action"),
            request_id=_require_int(obj, "request_id", "action", minimum=1),
            action=_require_binary_vector(obj, "action", "action", length=ACTION_DIM),
            buttons=_require_str_list(obj, "buttons", "action"),
            inputs=_require_str_list(obj, "inputs", "action"),
            client_ts=_optional_float(obj, "client_ts", "action") or 0.0,
        )


@dataclass(frozen=True)
class CancelCommand:
    """Python -> game: abandon a request and release its buttons."""

    instance_id: str
    request_id: int
    reason: str = ""
    client_ts: float = 0.0
    kind: MessageKind = MessageKind.CANCEL
    version: int = PROTOCOL_VERSION
    client_session_id: str = ""

    def __post_init__(self) -> None:
        if not self.client_session_id:
            raise ProtocolError("cancel.client_session_id must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "version": self.version,
            "instance_id": self.instance_id,
            "client_session_id": self.client_session_id,
            "request_id": self.request_id,
            "reason": self.reason,
            "client_ts": self.client_ts,
        }

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "CancelCommand":
        _check_envelope(obj, "cancel")
        return cls(
            instance_id=_require_str(obj, "instance_id", "cancel"),
            client_session_id=_require_str(obj, "client_session_id", "cancel"),
            request_id=_require_int(obj, "request_id", "cancel", minimum=1),
            reason=_require_str(obj, "reason", "cancel", allow_empty=True),
            client_ts=_optional_float(obj, "client_ts", "cancel") or 0.0,
        )


@dataclass(frozen=True)
class ReleaseCommand:
    """Python -> game: release every held button (episode end, shutdown)."""

    instance_id: str
    reason: str = ""
    client_ts: float = 0.0
    kind: MessageKind = MessageKind.RELEASE
    version: int = PROTOCOL_VERSION
    client_session_id: str = ""

    def __post_init__(self) -> None:
        if not self.client_session_id:
            raise ProtocolError("release.client_session_id must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "version": self.version,
            "instance_id": self.instance_id,
            "client_session_id": self.client_session_id,
            "reason": self.reason,
            "client_ts": self.client_ts,
        }

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "ReleaseCommand":
        _check_envelope(obj, "release")
        return cls(
            instance_id=_require_str(obj, "instance_id", "release"),
            client_session_id=_require_str(obj, "client_session_id", "release"),
            reason=_require_str(obj, "reason", "release", allow_empty=True),
            client_ts=_optional_float(obj, "client_ts", "release") or 0.0,
        )


@dataclass(frozen=True)
class ResetCommand:
    """Python -> game: end the current boss fight and start a named one.

    A reset is not an action: it changes the world rather than the buttons.  The receiver
    releases everything it holds, ends the boss fight in progress (the same return-to-
    ``GG_Workshop`` path the game uses when the knight dies), walks the knight into
    ``scene``, and acknowledges only once that fight is live -- reporting intermediate
    phases as :attr:`AckStatus.PROGRESS` acks.

    ``scene`` is a Hollow Knight **scene name** (``GG_Radiance``), never a display name:
    the game side resolves it against the statues it finds in ``GG_Workshop``, so the
    vocabulary belongs to the game rather than to this protocol.  ``level`` selects the
    Hall of Gods attunement tier (0, 1, 2) and becomes the fight's ``BossLevel``.
    ``timeout_ms`` is the receiver's own budget for the whole sequence; it is advisory to
    Python, which keeps its own timeout.
    """

    instance_id: str
    request_id: int
    scene: str
    level: int = 0
    timeout_ms: int = 20000
    client_ts: float = 0.0
    kind: MessageKind = MessageKind.RESET
    version: int = PROTOCOL_VERSION
    client_session_id: str = ""

    def __post_init__(self) -> None:
        if not self.client_session_id:
            raise ProtocolError("reset.client_session_id must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "version": self.version,
            "instance_id": self.instance_id,
            "client_session_id": self.client_session_id,
            "request_id": self.request_id,
            "scene": self.scene,
            "level": self.level,
            "timeout_ms": self.timeout_ms,
            "client_ts": self.client_ts,
        }

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "ResetCommand":
        _check_envelope(obj, "reset")
        level = obj.get("level", 0)
        _require(
            isinstance(level, int) and not isinstance(level, bool) and level >= 0,
            f"reset.level must be a non-negative integer, got {level!r}",
        )
        timeout_ms = obj.get("timeout_ms", 20000)
        _require(
            isinstance(timeout_ms, int) and not isinstance(timeout_ms, bool) and timeout_ms > 0,
            f"reset.timeout_ms must be a positive integer, got {timeout_ms!r}",
        )
        return cls(
            instance_id=_require_str(obj, "instance_id", "reset"),
            client_session_id=_require_str(obj, "client_session_id", "reset"),
            request_id=_require_int(obj, "request_id", "reset", minimum=1),
            scene=_require_str(obj, "scene", "reset"),
            level=level,
            timeout_ms=timeout_ms,
            client_ts=_optional_float(obj, "client_ts", "reset") or 0.0,
        )


@dataclass(frozen=True)
class PingMessage:
    """Python -> game: liveness check."""

    instance_id: str
    request_id: int
    client_ts: float = 0.0
    kind: MessageKind = MessageKind.PING
    version: int = PROTOCOL_VERSION
    client_session_id: str = ""

    def __post_init__(self) -> None:
        if not self.client_session_id:
            raise ProtocolError("ping.client_session_id must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "version": self.version,
            "instance_id": self.instance_id,
            "client_session_id": self.client_session_id,
            "request_id": self.request_id,
            "client_ts": self.client_ts,
        }

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "PingMessage":
        _check_envelope(obj, "ping")
        return cls(
            instance_id=_require_str(obj, "instance_id", "ping"),
            client_session_id=_require_str(obj, "client_session_id", "ping"),
            request_id=_require_int(obj, "request_id", "ping", minimum=1),
            client_ts=_optional_float(obj, "client_ts", "ping") or 0.0,
        )


@dataclass(frozen=True)
class ActionAck:
    """Game -> Python: the status of one request."""

    instance_id: str
    request_id: int
    status: AckStatus
    detail: str = ""
    server_ts: float = 0.0
    frame_id: int | None = None
    kind: MessageKind = MessageKind.ACK
    version: int = PROTOCOL_VERSION
    #: Echo of the command's session id.  Empty only for an ack constructed directly in a
    #: test; a decoded ack always carries it (the decoder requires it).
    client_session_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": self.kind.value,
            "version": self.version,
            "instance_id": self.instance_id,
            "client_session_id": self.client_session_id,
            "request_id": self.request_id,
            "status": self.status.value,
            "detail": self.detail,
            "server_ts": self.server_ts,
        }
        if self.frame_id is not None:
            payload["frame_id"] = self.frame_id
        return payload

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "ActionAck":
        _check_envelope(obj, "ack")
        status_raw = obj.get("status")
        _require(isinstance(status_raw, str), "ack.status must be a string")
        try:
            status = AckStatus(status_raw)
        except ValueError as exc:
            raise ProtocolError(f"ack.status {status_raw!r} is not a known status") from exc
        frame_id = obj.get("frame_id")
        if frame_id is not None:
            _require(
                isinstance(frame_id, int) and not isinstance(frame_id, bool),
                "ack.frame_id must be an integer when present",
            )
        return cls(
            instance_id=_require_str(obj, "instance_id", "ack"),
            client_session_id=_require_str(obj, "client_session_id", "ack"),
            request_id=_require_int(obj, "request_id", "ack", minimum=1),
            status=status,
            detail=_require_str(obj, "detail", "ack", allow_empty=True),
            server_ts=_optional_float(obj, "server_ts", "ack") or 0.0,
            frame_id=frame_id,
        )


@dataclass(frozen=True)
class ErrorMessage:
    """Game -> Python: a request could not be handled."""

    instance_id: str
    code: str
    detail: str = ""
    request_id: int | None = None
    server_ts: float = 0.0
    kind: MessageKind = MessageKind.ERROR
    version: int = PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": self.kind.value,
            "version": self.version,
            "instance_id": self.instance_id,
            "code": self.code,
            "detail": self.detail,
            "server_ts": self.server_ts,
        }
        if self.request_id is not None:
            payload["request_id"] = self.request_id
        return payload

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "ErrorMessage":
        _check_envelope(obj, "error")
        request_id = obj.get("request_id")
        if request_id is not None:
            _require(
                isinstance(request_id, int) and not isinstance(request_id, bool),
                "error.request_id must be an integer when present",
            )
        return cls(
            instance_id=_require_str(obj, "instance_id", "error"),
            code=_require_str(obj, "code", "error"),
            detail=_require_str(obj, "detail", "error", allow_empty=True),
            request_id=request_id,
            server_ts=_optional_float(obj, "server_ts", "error") or 0.0,
        )


Message = (
    ActionCommand
    | CancelCommand
    | ReleaseCommand
    | ResetCommand
    | PingMessage
    | ActionAck
    | ErrorMessage
)

_DECODERS = {
    MessageKind.ACTION: ActionCommand.from_dict,
    MessageKind.CANCEL: CancelCommand.from_dict,
    MessageKind.RELEASE: ReleaseCommand.from_dict,
    MessageKind.RESET: ResetCommand.from_dict,
    MessageKind.PING: PingMessage.from_dict,
    MessageKind.ACK: ActionAck.from_dict,
    MessageKind.ERROR: ErrorMessage.from_dict,
}


def encode_message(message: Any) -> str:
    """Serialise a protocol message to one newline-terminated JSON line."""
    if hasattr(message, "to_dict"):
        payload = message.to_dict()
    elif isinstance(message, Mapping):
        payload = dict(message)
    else:
        raise ProtocolError(f"cannot encode {type(message).__name__}")
    return json.dumps(payload, separators=(",", ":"), sort_keys=False) + "\n"


def decode_message(line: str | bytes) -> Message:
    """Parse and validate one protocol line.

    Raises :class:`ProtocolError` for anything malformed, of the wrong version, or of an
    unknown kind.  A caller that receives foreign or corrupt data gets a typed error
    rather than a silently mis-applied command.
    """
    if isinstance(line, (bytes, bytearray)):
        try:
            text = bytes(line).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError(f"message is not valid UTF-8: {exc}") from exc
    else:
        text = line
    text = text.strip()
    _require(bool(text), "message is empty")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"message is not valid JSON: {exc.msg} at pos {exc.pos}") from exc
    kind = _check_envelope(obj, "message")
    return _DECODERS[kind](obj)
