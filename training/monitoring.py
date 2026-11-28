"""Metrics sinks.

The project already defines the logging boundary -- :class:`hk_rl_env.rl.metrics.MetricsWriter`
-- and ships two writers that need nothing but the standard library.  This module adds only
what a training run needs on top of it, and imports no third-party package at module load:

* :class:`CompositeMetricsWriter` fans one record out to several sinks (a JSONL file *and*
  memory, say), so the trainer writes a record once;
* :class:`SummaryWriterAdapter` adapts an already-constructed TensorBoard-style
  ``SummaryWriter`` to the same protocol.  The adapter itself imports nothing: if the caller
  has one, it is reused; if not, the project's own writers are what get used.
* :func:`build_tensorboard_writer` constructs one *lazily*, only when a run asks for a
  TensorBoard directory, so every other run keeps working without the package installed.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from hk_rl_env.rl.metrics import InMemoryMetricsLogger, MetricsWriter

__all__ = [
    "CompositeMetricsWriter",
    "SummaryWriterAdapter",
    "build_metrics_writer",
    "build_tensorboard_writer",
    "TensorBoardSummaryWriter",
]

#: A ``SummaryWriter``-shaped object: anything with ``add_scalar(tag, value, step)``.
TensorBoardSummaryWriter = Any


class CompositeMetricsWriter:
    """Writes every record to each of several writers."""

    def __init__(self, writers: Sequence[MetricsWriter]) -> None:
        self.writers = list(writers)

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        for writer in self.writers:
            writer.log(metrics, step)

    def __len__(self) -> int:
        return len(self.writers)


class SummaryWriterAdapter:
    """The project's ``MetricsWriter`` protocol over a TensorBoard ``SummaryWriter``.

    The adapter takes the writer, it does not create one: this project has no TensorBoard
    dependency and does not add one.  Constructing it against a real ``SummaryWriter`` is
    what makes TensorBoard "reused rather than replaced".
    """

    def __init__(self, writer: TensorBoardSummaryWriter, *, flush: bool = False) -> None:
        if not hasattr(writer, "add_scalar"):
            raise TypeError(
                "the wrapped writer must expose add_scalar(tag, value, step) -- a "
                f"torch.utils.tensorboard.SummaryWriter does; got {type(writer).__name__}"
            )
        self.writer = writer
        self.flush_every_write = flush

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        for key, value in metrics.items():
            self.writer.add_scalar(key, float(value), int(step))
        if self.flush_every_write and hasattr(self.writer, "flush"):
            self.writer.flush()

    def flush(self) -> None:
        flush = getattr(self.writer, "flush", None)
        if callable(flush):
            flush()

    def close(self) -> None:
        close = getattr(self.writer, "close", None)
        if callable(close):
            close()


def build_tensorboard_writer(
    directory: str,
    *,
    comment: str = "",
    flush_every_write: bool = False,
) -> SummaryWriterAdapter:
    """A TensorBoard sink for ``directory``, constructed only when one is asked for.

    TensorBoard is an optional tool, not a requirement of the environment or of training:
    the import happens here, so a run that does not configure ``training.tensorboard_dir``
    never needs the package.  Asking for TensorBoard without it installed is an error that
    names the install command rather than a silent no-op.
    """
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:  # pragma: no cover - depends on the installation
        raise ImportError(
            "training.tensorboard_dir is set but TensorBoard is not installed; run "
            "`pip install tensorboard` (or remove the setting)"
        ) from exc
    writer = SummaryWriter(log_dir=directory, comment=comment)
    return SummaryWriterAdapter(writer, flush=flush_every_write)


def build_metrics_writer(
    *,
    path: str | None = None,
    extra: Iterable[MetricsWriter] | None = None,
    in_memory: bool = False,
) -> MetricsWriter:
    """Assemble the writers a run should log through.

    Always returns something, so a caller never has to special-case "no logging configured":
    a JSONL file when ``path`` is given, an in-memory list when ``in_memory`` is set, and any
    further writers the caller passes.
    """
    writers: list[MetricsWriter] = []
    if path:
        from hk_rl_env.rl.metrics import JsonlMetricsLogger

        writers.append(JsonlMetricsLogger(path))
    if in_memory:
        writers.append(InMemoryMetricsLogger())
    writers.extend(extra or ())
    if not writers:
        writers.append(InMemoryMetricsLogger())
    if len(writers) == 1:
        return writers[0]
    return CompositeMetricsWriter(writers)
