"""Stage 2 of the state pipeline: JSON decoding.

Deliberately knows nothing about the game schema — it turns one JSONL line into a
mapping or a typed parse error.  This keeps "is this valid JSON?" separate from "is
this a valid game state?".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

__all__ = ["ParseOutcome", "parse_line", "PARSE_OK", "PARSE_EMPTY", "PARSE_NOT_OBJECT", "PARSE_BAD_JSON"]


PARSE_OK = "ok"
PARSE_EMPTY = "empty"
PARSE_NOT_OBJECT = "not_object"
PARSE_BAD_JSON = "bad_json"


@dataclass(frozen=True)
class ParseOutcome:
    """Result of decoding one JSONL line."""

    status: str
    obj: Mapping[str, Any] | None = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == PARSE_OK


def parse_line(line: str | bytes) -> ParseOutcome:
    """Decode one JSONL line.

    * Blank/whitespace-only input -> :data:`PARSE_EMPTY` (not an error; the reader
      simply skips it).
    * Valid JSON that is not an object -> :data:`PARSE_NOT_OBJECT`.
    * Anything else -> :data:`PARSE_BAD_JSON`, with the decoder message in ``detail``.

    A UTF-8 decoding failure on ``bytes`` input is reported as :data:`PARSE_BAD_JSON`
    rather than raised, so one corrupt line can never abort a read loop.
    """
    if isinstance(line, (bytes, bytearray)):
        try:
            text = bytes(line).decode("utf-8")
        except UnicodeDecodeError as exc:
            return ParseOutcome(PARSE_BAD_JSON, None, f"utf-8 decode error: {exc}")
    else:
        text = line

    stripped = text.strip()
    if not stripped:
        return ParseOutcome(PARSE_EMPTY)

    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return ParseOutcome(PARSE_BAD_JSON, None, f"{exc.msg} at pos {exc.pos}")

    if not isinstance(value, dict):
        return ParseOutcome(PARSE_NOT_OBJECT, None, f"top-level JSON is {type(value).__name__}")

    return ParseOutcome(PARSE_OK, value)
