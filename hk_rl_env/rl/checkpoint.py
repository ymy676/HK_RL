"""Checkpoint save and restore.

Framework-free: a checkpoint is a small container of named numpy arrays plus a JSON-safe
metadata block and a step number.  That is enough to persist whatever a training loop owns
-- a replay buffer's ``state_dict()``, running statistics, an update counter -- without
importing a training stack, and without pickle (arrays are stored, not arbitrary objects).

Writes are atomic (a temporary file is written and then ``os.replace``d into place), so an
interrupted save never leaves a half-written checkpoint behind.  A format version and a
SHA-256 of the metadata are recorded so a corrupted or foreign file is rejected rather than
silently misread.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

__all__ = [
    "Checkpoint",
    "CheckpointError",
    "save_checkpoint",
    "load_checkpoint",
    "CheckpointManager",
    "CHECKPOINT_FORMAT_VERSION",
]

#: Bumped whenever the on-disk layout changes; readers reject anything else.
CHECKPOINT_FORMAT_VERSION = 1

#: Metadata keys the file owns; a caller must not collide with them.
_RESERVED = ("__meta__",)


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be written or read safely."""


@dataclass
class Checkpoint:
    """A loaded checkpoint: a step, metadata and named arrays."""

    step: int
    created_at: float
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def array(self, name: str) -> np.ndarray:
        if name not in self.arrays:
            raise KeyError(f"checkpoint has no array {name!r}; has {sorted(self.arrays)}")
        return self.arrays[name]

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "created_at": self.created_at,
            "arrays": {k: list(v.shape) for k, v in self.arrays.items()},
            "meta": dict(self.meta),
        }


def _meta_hash(meta: Mapping[str, Any]) -> str:
    blob = json.dumps(meta, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def save_checkpoint(
    path: str | os.PathLike[str],
    *,
    step: int,
    arrays: Mapping[str, np.ndarray] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``arrays``/``meta`` at ``step`` to ``path`` atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    for name, value in (arrays or {}).items():
        if name in _RESERVED or name.startswith("__"):
            raise CheckpointError(f"array name {name!r} is reserved")
        payload[name] = np.asarray(value)
    header: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT_VERSION,
        "step": int(step),
        "created_at": time.time(),
        "meta": dict(meta or {}),
        "array_names": sorted(payload),
    }
    header["meta_sha256"] = _meta_hash(header["meta"])
    payload["__meta__"] = np.asarray(json.dumps(header, default=str))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: str | os.PathLike[str]) -> Checkpoint:
    """Load a checkpoint written by :func:`save_checkpoint`."""
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"checkpoint not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        if "__meta__" not in data:
            raise CheckpointError(f"{path} is not a checkpoint (no metadata)")
        header = json.loads(str(data["__meta__"]))
        if header.get("format") != CHECKPOINT_FORMAT_VERSION:
            raise CheckpointError(
                f"unsupported checkpoint format {header.get('format')!r} "
                f"(this build reads {CHECKPOINT_FORMAT_VERSION})"
            )
        meta = header.get("meta", {})
        if header.get("meta_sha256") != _meta_hash(meta):
            raise CheckpointError(f"{path} metadata hash mismatch (corrupted file)")
        arrays: dict[str, np.ndarray] = {}
        for name in header.get("array_names", []):
            arrays[name] = np.array(data[name], copy=True)
        return Checkpoint(
            step=int(header.get("step", 0)),
            created_at=float(header.get("created_at", 0.0)),
            arrays=arrays,
            meta=dict(meta),
        )


class CheckpointManager:
    """Writes numbered checkpoints into one directory and can find the newest.

    Parameters
    ----------
    directory:
        Where checkpoints live (created if missing).
    prefix:
        Filename prefix; files are ``<prefix>_<step:08d>.npz``.
    keep_last:
        When set, older checkpoints beyond this many are deleted after each save.
    """

    def __init__(
        self,
        directory: str | os.PathLike[str],
        *,
        prefix: str = "ckpt",
        keep_last: int | None = None,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.keep_last = keep_last

    def path_for(self, step: int) -> Path:
        return self.directory / f"{self.prefix}_{int(step):08d}.npz"

    def save(
        self,
        step: int,
        *,
        arrays: Mapping[str, np.ndarray] | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Path:
        path = save_checkpoint(self.path_for(step), step=step, arrays=arrays, meta=meta)
        if self.keep_last is not None:
            self._prune()
        return path

    def list(self) -> list[Path]:
        """All checkpoints, oldest step first."""
        files = sorted(self.directory.glob(f"{self.prefix}_*.npz"))

        def step_of(p: Path) -> int:
            try:
                return int(p.stem.split("_")[-1])
            except ValueError:
                return -1

        return sorted(files, key=step_of)

    def latest(self) -> Path | None:
        files = self.list()
        return files[-1] if files else None

    def load_latest(self) -> Checkpoint:
        latest = self.latest()
        if latest is None:
            raise CheckpointError(f"no checkpoints in {self.directory}")
        return load_checkpoint(latest)

    def prune(self) -> None:
        """Delete older checkpoints so at most ``keep_last`` remain.

        A no-op when ``keep_last`` is unset.  Exposed because a caller that writes its
        checkpoints itself (rather than through :meth:`save`) still wants the same rotation.
        """
        if self.keep_last is not None:
            self._prune()

    def _prune(self) -> None:
        assert self.keep_last is not None
        files = self.list()
        for stale in files[: max(0, len(files) - self.keep_last)]:
            try:
                stale.unlink()
            except OSError:  # pragma: no cover - best effort
                pass
