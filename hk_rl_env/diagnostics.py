"""Logging setup and rate-limited diagnostics helpers.

The environment logs operational information (mode, instance id, frame id, state age,
reader health, malformed/duplicate/stale counts, action request ids, acknowledgment
status, timeouts, reward components, termination reason, worker failures, entity
truncation) but must not flood the log at 20 Hz.  :class:`RateLimitedLogger` is the tool
for the per-step messages: it emits the first occurrence immediately and then at most one
message per key per interval, always reporting how many occurrences were suppressed.

No secret or personal data is logged; every field written comes from configuration or
from the game state.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Mapping

__all__ = ["configure_logging", "get_logger", "RateLimitedLogger", "LOGGER_NAME"]

LOGGER_NAME = "hk_rl_env"


def configure_logging(
    level: str | int = "INFO",
    *,
    name: str = LOGGER_NAME,
    handler: logging.Handler | None = None,
    fmt: str = "%(asctime)s %(levelname)-7s %(name)s: %(message)s",
) -> logging.Logger:
    """Configure the package logger once and return it.

    Idempotent: calling it twice does not add a second handler, so importing and
    constructing several environments does not multiply log lines.
    """
    logger = logging.getLogger(name)
    if isinstance(level, str):
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    else:
        logger.setLevel(level)
    if handler is not None:
        handler.setFormatter(logging.Formatter(fmt))
        logger.addHandler(handler)
    elif not logger.handlers:
        stream = logging.StreamHandler()
        stream.setFormatter(logging.Formatter(fmt))
        logger.addHandler(stream)
    logger.propagate = False
    return logger


def get_logger(suffix: str | None = None) -> logging.Logger:
    return logging.getLogger(LOGGER_NAME if not suffix else f"{LOGGER_NAME}.{suffix}")


class RateLimitedLogger:
    """Emit a message at most once per ``interval_s`` per key."""

    def __init__(
        self,
        logger: logging.Logger,
        *,
        interval_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._logger = logger
        self._interval_s = float(interval_s)
        self._clock = clock
        self._last: dict[str, float] = {}
        self._suppressed: dict[str, int] = {}

    def log(self, key: str, level: int, message: str, *args: Any) -> bool:
        """Log ``message`` for ``key`` if the interval has elapsed.

        Returns True when the message was emitted.  When it is emitted after
        suppression, the suppressed count is appended so nothing is silently lost.
        """
        now = self._clock()
        last = self._last.get(key)
        if last is not None and (now - last) < self._interval_s:
            self._suppressed[key] = self._suppressed.get(key, 0) + 1
            return False
        suppressed = self._suppressed.pop(key, 0)
        self._last[key] = now
        if suppressed:
            self._logger.log(level, message + " (+%d suppressed)", *args, suppressed)
        else:
            self._logger.log(level, message, *args)
        return True

    def warning(self, key: str, message: str, *args: Any) -> bool:
        return self.log(key, logging.WARNING, message, *args)

    def info(self, key: str, message: str, *args: Any) -> bool:
        return self.log(key, logging.INFO, message, *args)

    def debug(self, key: str, message: str, *args: Any) -> bool:
        return self.log(key, logging.DEBUG, message, *args)

    def reset(self) -> None:
        self._last.clear()
        self._suppressed.clear()

    def suppressed_counts(self) -> Mapping[str, int]:
        return dict(self._suppressed)
