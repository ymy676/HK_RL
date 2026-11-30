#!/usr/bin/env python
"""Stop the current OBS Studio recording over obs-websocket v5 and verify the file.

Why this exists: the overnight supervisor must finish the recording and confirm the file
is on disk before suspending the machine.  OBS Studio's websocket plugin (v5 protocol) is
the only clean control surface; this is a small dependency-free client (no websocket
package in the training env).

Reads ``%APPDATA%/obs-studio/plugin_config/obs-websocket/config.json`` for the port,
password and ``server_enabled``.  The server must be enabled in OBS (the supervisor's run
config enables it before OBS is started).

Exit codes:
    0   recording stopped and the file exists with a stable size (or OBS was not recording)
    2   OBS websocket server disabled / unreachable
    3   stop request failed or the output file could not be verified
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import socket
import struct
import sys
import time
from pathlib import Path

HOST = "127.0.0.1"
DEFAULT_PORT = 4455
CONFIG = (
    Path(os.environ.get("APPDATA", ""))
    / "obs-studio"
    / "plugin_config"
    / "obs-websocket"
    / "config.json"
)
STOP_TIMEOUT_S = 90.0
VERIFY_STABLE_S = 4.0
OBS_LOGS = Path(os.environ.get("APPDATA", "")) / "obs-studio" / "logs"

#: RecordStateChanged events seen while waiting for another request's response.  OBS can
#: emit the stop event before the StopRecord response, so the two must be correlated.
_PENDING_EVENTS: list[dict] = []


def log(message: str) -> None:
    print(f"[obs] {message}", flush=True)


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("OBS websocket closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    first = _recv_exact(sock, 2)
    opcode = first[0] & 0x0F
    masked = bool(first[1] & 0x80)
    length = first[1] & 0x7F
    if length == 126:
        length = struct.unpack(">H", _recv_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack(">Q", _recv_exact(sock, 8))[0]
    mask = _recv_exact(sock, 4) if masked else None
    payload = _recv_exact(sock, length)
    if mask is not None:
        payload = bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))
    return opcode, payload


def _send_frame(sock: socket.socket, opcode: int, payload: bytes | str) -> None:
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    header = bytearray([0x80 | opcode])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header += struct.pack(">H", length)
    else:
        header.append(0x80 | 127)
        header += struct.pack(">Q", length)
    mask = os.urandom(4)
    header += mask
    masked = bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def send_json(sock: socket.socket, obj: dict) -> None:
    _send_frame(sock, 0x1, json.dumps(obj, separators=(",", ":")))


def recv_json(sock: socket.socket) -> dict:
    while True:
        opcode, payload = _recv_frame(sock)
        if opcode == 0x8:
            raise ConnectionError("OBS websocket closed")
        if opcode == 0x9:  # ping
            _send_frame(sock, 0xA, payload)
            continue
        if opcode == 0x1:
            return json.loads(payload.decode("utf-8"))
        # Ignore binary/continuation frames; OBS control messages are text and small.


def connect(host: str, port: int) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=10.0)
    sock.settimeout(20.0)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    request = (
        f"GET / HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    sock.sendall(request.encode("ascii"))
    response = b""
    while b"\r\n\r\n" not in response:
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("OBS websocket handshake closed")
        response += chunk
    status = response.split(b"\r\n", 1)[0]
    if b" 101 " not in status:
        raise ConnectionError(f"OBS websocket handshake rejected: {status!r}")
    return sock


def authenticate(sock: socket.socket, password: str) -> None:
    hello = recv_json(sock)
    if hello.get("op") != 0:
        raise ConnectionError(f"expected OBS Hello, got {hello!r}")
    data = hello.get("d") or {}
    rpc_version = int(data.get("rpcVersion", 1))
    identify: dict = {"rpcVersion": rpc_version, "eventSubscriptions": 2047}
    auth = data.get("authentication")
    if auth:
        salt = str(auth.get("salt", ""))
        challenge = str(auth.get("challenge", ""))
        secret = base64.b64encode(
            hashlib.sha256((password + salt).encode("utf-8")).digest()
        ).decode("ascii")
        identify["authentication"] = base64.b64encode(
            hashlib.sha256((secret + challenge).encode("utf-8")).digest()
        ).decode("ascii")
    send_json(sock, {"op": 1, "d": identify})
    reply = recv_json(sock)
    if reply.get("op") != 2:
        raise ConnectionError(f"OBS Identify rejected: {reply!r}")
    log("websocket identified")


def request(sock: socket.socket, request_type: str, request_id: str) -> dict:
    send_json(
        sock,
        {
            "op": 6,
            "d": {"requestType": request_type, "requestId": request_id},
        },
    )
    deadline = time.time() + 20.0
    while time.time() < deadline:
        message = recv_json(sock)
        if message.get("op") == 7:
            body = message.get("d") or {}
            if body.get("requestId") == request_id:
                return body
        elif message.get("op") == 5:
            event = message.get("d") or {}
            if event.get("eventType") == "RecordStateChanged":
                _PENDING_EVENTS.append(event)
    raise TimeoutError(f"OBS {request_type} response timed out")


def wait_for_stop_event(sock: socket.socket, timeout_s: float) -> dict | None:
    def stopped(event: dict) -> bool:
        data = event.get("eventData") or {}
        return data.get("outputActive") is False

    # The event may have arrived while the StopRecord response was being read.
    for event in list(_PENDING_EVENTS):
        if stopped(event):
            _PENDING_EVENTS.remove(event)
            return event

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        message = recv_json(sock)
        if message.get("op") != 5:
            continue
        event = message.get("d") or {}
        if event.get("eventType") == "RecordStateChanged" and stopped(event):
            return event
    return None


def path_from_obs_log() -> str | None:
    """The current recording path from the newest OBS log.

    OBS 32's ``RecordStateChanged`` event can arrive without ``outputPath`` even though the
    file was written and finalised.  The log always has
    ``[mp4 output: ...] Writing Hybrid MP4/MOV file '...'`` for the session, so fall back to
    that rather than declaring the recording unverifiable.
    """
    try:
        logs = sorted(OBS_LOGS.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return None
    for log in logs[:2]:
        try:
            text = log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        matches = re.findall(r"Writing .*?file '([^']+)'", text)
        if matches:
            return matches[-1]
    return None


def verify_file(path: str | None) -> bool:
    if not path:
        log("OBS did not report an output path")
        return False
    output = Path(path)
    if not output.is_file():
        log(f"recording file does not exist: {output}")
        return False
    stable = 0
    last_size = -1
    deadline = time.time() + 30.0
    while time.time() < deadline:
        try:
            size = output.stat().st_size
        except OSError as exc:
            log(f"cannot stat recording file: {exc}")
            return False
        if size == last_size:
            stable += 1
        else:
            stable = 0
            last_size = size
        if stable >= int(VERIFY_STABLE_S):
            log(f"recording saved: {output} ({size:,} bytes, stable)")
            return True
        time.sleep(1.0)
    log(f"recording file size did not stabilise: {output}")
    return False


def main() -> int:
    if not CONFIG.is_file():
        log(f"OBS websocket config missing: {CONFIG}")
        return 2
    try:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log(f"cannot read OBS websocket config: {exc}")
        return 2
    if not config.get("server_enabled", False):
        log("OBS websocket server is disabled in config.json")
        return 2
    port = int(config.get("server_port", DEFAULT_PORT))
    password = str(config.get("server_password", ""))

    try:
        sock = connect(HOST, port)
        authenticate(sock, password)
        status = request(sock, "GetRecordStatus", "status")
        if not (status.get("requestStatus") or {}).get("result", False):
            log(f"GetRecordStatus failed: {status!r}")
            return 3
        data = status.get("responseData") or {}
        if not data.get("outputActive"):
            log("OBS is not recording; nothing to stop")
            return 0
        log(
            f"recording active: {data.get('outputTimecode')} "
            f"{data.get('outputBytes')} bytes"
        )
        stop = request(sock, "StopRecord", "stop")
        if not (stop.get("requestStatus") or {}).get("result", False):
            log(f"StopRecord failed: {stop!r}")
            return 3
        event = wait_for_stop_event(sock, STOP_TIMEOUT_S)
        if event is None:
            log("did not see RecordStateChanged(outputActive=false)")
            return 3
        output_path = (event.get("eventData") or {}).get("outputPath")
        if not output_path:
            output_path = path_from_obs_log()
            if output_path:
                log(f"event had no outputPath; using OBS log path: {output_path}")
        if not verify_file(output_path):
            return 3
        log("OBS recording stopped and verified")
        return 0
    except (OSError, ConnectionError, TimeoutError, ValueError) as exc:
        log(f"OBS control failed: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
