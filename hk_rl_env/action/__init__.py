"""Action definitions, protocol, client and transports.

The action layer is split so that each concern can be tested and replaced alone:

``spec``        what an action *is* (buttons, semantics).
``protocol``    what a command *looks like* on the wire, and its lifecycle stages.
``client``      the request-id counter, retries, timeouts, routing and dedup.
``transports``  how bytes actually move (mock, null, socket, named-pipe stub).

Action definitions are transport-independent by construction: nothing in ``spec`` or
``client`` assumes a key binding, a socket, or a game-side API.
"""

from __future__ import annotations

from .client import ActionClientError, ActionClientStats, CommandHandle, GameActionClient
from .protocol import (
    PROTOCOL_VERSION,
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
    PingMessage,
    ProtocolError,
    ReleaseCommand,
    decode_message,
    encode_message,
)
from .spec import (
    ACTION_BUTTONS,
    ACTION_DIM,
    DEFAULT_BUTTON_BINDINGS,
    NOOP_BUTTON,
    NOOP_INDEX,
    InvalidActionError,
    ResolvedAction,
    action_mask,
    bind_buttons,
    button_names,
    is_attack_like,
    resolve_action,
)
from .transports import (
    MockTransport,
    NamedPipeTransport,
    NullTransport,
    SocketTransport,
    Transport,
    TransportError,
    build_transport,
)

__all__ = [
    # spec
    "ACTION_BUTTONS",
    "ACTION_DIM",
    "DEFAULT_BUTTON_BINDINGS",
    "NOOP_BUTTON",
    "NOOP_INDEX",
    "InvalidActionError",
    "ResolvedAction",
    "action_mask",
    "bind_buttons",
    "button_names",
    "is_attack_like",
    "resolve_action",
    # protocol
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
    "PingMessage",
    "ActionAck",
    "ErrorMessage",
    "Message",
    "encode_message",
    "decode_message",
    # client
    "GameActionClient",
    "CommandHandle",
    "ActionClientStats",
    "ActionClientError",
    # transports
    "Transport",
    "TransportError",
    "MockTransport",
    "NullTransport",
    "SocketTransport",
    "NamedPipeTransport",
    "build_transport",
]
