"""Freeze the live training games while the PPO update runs.

Collection is synchronous: every training instance has finished its step, and no command is
in flight when ``RolloutCollector.collect`` returns.  The update that follows needs no game,
so leaving the games running only means the fight advances while the policy is changing: the
knight can be hit, a boss can move, and the first frame after the update is a different state
from the one the rollout ended on.

This module suspends the training **processes** for that window and resumes them before the
next rollout.  It is deliberately process-level rather than an in-game pause: it freezes the
whole simulation (physics, animations, timers, the state producer), needs no change to the
receiver protocol and no rebuild of the mod, and cannot be defeated by a scene that does not
implement the game's own pause path.

Windows only, and only for live runs: ``training.freeze_registry`` names the launcher's
``instances.json``.  Mock and replay runs have no registry and never call into here.  A
process that has already exited is skipped, not fatal -- the collector will disable that
instance for its own reasons.

If the Python process is killed while a game is suspended, the game stays suspended; there is
no way to run a resume handler after ``SIGKILL``.  A normal exit, an exception or Ctrl+C all
resume through the ``finally`` in the training loop.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = ["ProcessFreezer", "build_process_freezer", "registry_pids"]

LOG = logging.getLogger("training.freeze")

#: Windows access right needed to suspend a process without touching its memory or threads.
_PROCESS_SUSPEND_RESUME = 0x0800

if os.name == "nt":  # pragma: no branch - the live workflow is Windows-only
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")

    _OpenProcess = _kernel32.OpenProcess
    _OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _OpenProcess.restype = wintypes.HANDLE

    _CloseHandle = _kernel32.CloseHandle
    _CloseHandle.argtypes = [wintypes.HANDLE]
    _CloseHandle.restype = wintypes.BOOL

    _NtSuspendProcess = _ntdll.NtSuspendProcess
    _NtSuspendProcess.argtypes = [wintypes.HANDLE]
    _NtSuspendProcess.restype = ctypes.c_long

    _NtResumeProcess = _ntdll.NtResumeProcess
    _NtResumeProcess.argtypes = [wintypes.HANDLE]
    _NtResumeProcess.restype = ctypes.c_long

    def _apply(pid: int, suspend: bool) -> bool:
        handle = _OpenProcess(_PROCESS_SUSPEND_RESUME, False, int(pid))
        if not handle:
            return False
        try:
            call = _NtSuspendProcess if suspend else _NtResumeProcess
            return call(handle) == 0
        finally:
            _CloseHandle(handle)

else:  # pragma: no cover - every live run is on Windows
    def _apply(pid: int, suspend: bool) -> bool:
        return False


def registry_pids(
    path: str | Path,
    *,
    instance_ids: Sequence[str] | None = None,
) -> dict[str, int]:
    """The ``{instance_id: pid}`` map from a live run's ``instances.json``.

    Only rows with a string id and an integer pid are kept; the launcher writes exactly that
    shape.  ``instance_ids`` restricts the result to the training instances, so evaluation
    processes are never suspended -- they have work to do during the update.
    """
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = document.get("instances") or []
    wanted = None if instance_ids is None else set(str(i) for i in instance_ids)
    pids: dict[str, int] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        instance_id = row.get("instance_id")
        pid = row.get("pid")
        if not isinstance(instance_id, str) or isinstance(pid, bool) or not isinstance(pid, int):
            continue
        if wanted is not None and instance_id not in wanted:
            continue
        pids[instance_id] = pid
    return pids


class ProcessFreezer:
    """Suspend and resume a set of game processes as one unit.

    ``freeze`` is idempotent in the sense that a second call before ``resume`` does nothing
    (the pids are already on the suspended list).  ``resume`` only resumes processes this
    object actually suspended, so a process that failed to open is never "resumed" blindly.
    """

    def __init__(self, pids: Mapping[str, int]) -> None:
        self._pids = {str(key): int(value) for key, value in pids.items()}
        self._suspended: list[tuple[str, int]] = []

    @property
    def pids(self) -> dict[str, int]:
        return dict(self._pids)

    @property
    def suspended(self) -> tuple[str, ...]:
        return tuple(instance_id for instance_id, _ in self._suspended)

    def freeze(self) -> tuple[str, ...]:
        """Suspend every process that is not already suspended.  Returns the suspended ids."""
        if self._suspended:
            return self.suspended
        if os.name != "nt":
            LOG.warning("freeze requested on a non-Windows host; the games are left running")
            return ()
        suspended: list[tuple[str, int]] = []
        for instance_id, pid in self._pids.items():
            if _apply(pid, suspend=True):
                suspended.append((instance_id, pid))
            else:
                LOG.warning(
                    "could not suspend %s (pid %s); it keeps running during the update",
                    instance_id,
                    pid,
                )
        self._suspended = suspended
        return self.suspended

    def resume(self) -> None:
        """Resume every process this object suspended."""
        if os.name != "nt":
            self._suspended = []
            return
        for instance_id, pid in self._suspended:
            if not _apply(pid, suspend=False):
                LOG.warning("could not resume %s (pid %s)", instance_id, pid)
        self._suspended = []

    def __enter__(self) -> "ProcessFreezer":
        self.freeze()
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.resume()
        return False


def build_process_freezer(
    registry_path: str | Path,
    *,
    instance_ids: Sequence[str] | None = None,
) -> ProcessFreezer:
    """A freezer for the training instances named by a run registry.

    Raises :class:`OSError` when the registry cannot be read, so a configuration that asked
    for a freeze fails at construction rather than silently training with the games running.
    """
    return ProcessFreezer(registry_pids(registry_path, instance_ids=instance_ids))
