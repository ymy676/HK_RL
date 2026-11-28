"""One inference thread for the rollout workers: dynamic micro-batching.

The collector's env steps stay on their own threads -- an action send, acknowledgement and
decision-frame wait cannot be batched.  What can be batched is the model call: this server
gathers the observations of every worker that is ready, runs one
:meth:`~training.policy.BernoulliPolicy.act_batch`, and hands each worker back its own
:class:`~training.policy.PolicyStep`.

The server is deliberately the **only** caller of the model during collection.  That removes
the N-way CUDA context/launch contention (and the CPU GIL contention) of N concurrent batch-1
forwards.  Requests are gathered dynamically with a short window rather than a fixed barrier,
so a worker returning from a reset does not stall the others.

Failure isolation matches the collector's: a batch-level forward error falls back to individual
calls, so a malformed frame disables only its worker.  A closed server fails every remaining
request with :class:`BatcherClosed`, which the collector treats as cancellation rather than a
policy failure.
"""

from __future__ import annotations

import dataclasses
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .policy import BernoulliPolicy, PolicyStep

__all__ = [
    "BatcherError",
    "BatcherClosed",
    "BatcherTimeout",
    "BatchingStats",
    "BatchedPolicyServer",
]


class BatcherError(RuntimeError):
    """The inference batcher could not serve a request."""


class BatcherClosed(BatcherError):
    """The batcher was closed or the rollout ended; this is cancellation, not a failure."""


class BatcherTimeout(BatcherError):
    """The batcher did not answer within the request budget."""


_SENTINEL = object()


@dataclass
class BatchingStats:
    """What one rollout's inference batching did.  Mutable, owned by the server."""

    enabled: bool = True
    requests: int = 0
    batches: int = 0
    batch_size_sum: int = 0
    max_batch: int = 0
    forward_s: float = 0.0
    wait_s: float = 0.0
    fallbacks: int = 0
    timeouts: int = 0

    def as_metrics(self, *, prefix: str = "sampling/inference/") -> dict[str, float]:
        batches = self.batches
        requests = self.requests
        return {
            f"{prefix}enabled": 1.0 if self.enabled else 0.0,
            f"{prefix}requests": float(requests),
            f"{prefix}batches": float(batches),
            f"{prefix}mean_batch": float(self.batch_size_sum / batches) if batches else 0.0,
            f"{prefix}max_batch": float(self.max_batch),
            f"{prefix}mean_forward_ms": (
                float(1000.0 * self.forward_s / batches) if batches else 0.0
            ),
            f"{prefix}mean_wait_ms": (
                float(1000.0 * self.wait_s / requests) if requests else 0.0
            ),
            f"{prefix}fallbacks": float(self.fallbacks),
            f"{prefix}timeouts": float(self.timeouts),
        }


class _Request:
    __slots__ = ("observation", "hidden", "event", "cancelled", "step", "error")

    def __init__(self, observation: Mapping[str, Any], hidden: Any) -> None:
        self.observation = observation
        self.hidden = hidden
        self.event = threading.Event()
        self.cancelled = threading.Event()
        self.step: PolicyStep | None = None
        self.error: BaseException | None = None


class BatchedPolicyServer:
    """Serve ``policy.act_batch`` from one background thread.

    ``batch_size=None`` drains every ready request; an integer caps the batch.  ``gather_ms``
    is how long the first request waits for company; 0 forwards immediately.
    """

    def __init__(
        self,
        policy: BernoulliPolicy,
        *,
        batch_size: int | None = None,
        gather_ms: float = 2.0,
        timeout_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not callable(getattr(policy, "act_batch", None)):
            raise TypeError("the policy does not implement act_batch")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be >= 1 or None, got {batch_size}")
        if gather_ms < 0:
            raise ValueError(f"gather_ms must be >= 0, got {gather_ms}")
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}")
        self.policy = policy
        self.batch_size = None if batch_size is None else int(batch_size)
        self.gather_s = float(gather_ms) / 1000.0
        self.timeout_s = float(timeout_s)
        self._clock = clock
        self._queue: queue.Queue[Any] = queue.Queue()
        self._lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._stats = BatchingStats()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name="hk-inference-batcher", daemon=True
        )
        self._thread.start()

    # ------------------------------------------------------------------ requests
    def act(
        self,
        observation: Mapping[str, Any],
        hidden: Any = None,
        *,
        timeout_s: float | None = None,
    ) -> PolicyStep:
        """Submit one observation and wait for its :class:`PolicyStep`."""
        with self._lock:
            if self._closed:
                raise BatcherClosed("the inference batcher is closed")
            request = _Request(observation, hidden)
            self._queue.put(request)
            with self._stats_lock:
                self._stats.requests += 1

        budget = self.timeout_s if timeout_s is None else float(timeout_s)
        started = self._clock()
        finished = request.event.wait(budget)
        elapsed = max(0.0, self._clock() - started)
        with self._stats_lock:
            self._stats.wait_s += elapsed
        if not finished:
            request.cancelled.set()
            with self._stats_lock:
                self._stats.timeouts += 1
            raise BatcherTimeout(
                f"the inference batcher did not answer within {budget:.3f}s"
            )
        if request.error is not None:
            raise request.error
        if request.step is None:  # defensive: the server should set one or an error
            raise BatcherError("the inference batcher returned neither a step nor an error")
        return request.step

    # ------------------------------------------------------------------ worker loop
    def _run(self) -> None:
        while True:
            try:
                first = self._queue.get()
            except Exception:  # noqa: BLE001 - the queue itself must not kill the thread
                continue
            if first is _SENTINEL:
                self._fail_queued(BatcherClosed("the inference batcher is closed"))
                return

            batch = [first]
            stop_after = False
            deadline = self._clock() + self.gather_s
            while self.batch_size is None or len(batch) < self.batch_size:
                remaining = deadline - self._clock()
                if remaining <= 0.0:
                    break
                try:
                    item = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if item is _SENTINEL:
                    stop_after = True
                    break
                batch.append(item)

            try:
                self._process(batch)
            except BaseException as exc:  # noqa: BLE001 - never let the daemon die
                self._fail_batch(batch, exc)
            if stop_after:
                self._fail_queued(BatcherClosed("the inference batcher is closed"))
                return

    def _process(self, batch: Sequence[_Request]) -> None:
        active = [request for request in batch if not request.cancelled.is_set()]
        if not active:
            return
        started = self._clock()
        try:
            steps = self.policy.act_batch(
                [request.observation for request in active],
                hidden=[request.hidden for request in active],
            )
        except Exception:  # noqa: BLE001 - isolate a poisoned frame per request
            self._fallback(active)
            return
        elapsed = max(0.0, self._clock() - started)
        with self._stats_lock:
            self._stats.batches += 1
            self._stats.batch_size_sum += len(active)
            self._stats.max_batch = max(self._stats.max_batch, len(active))
            self._stats.forward_s += elapsed
        if len(steps) != len(active):
            self._fail_batch(
                active,
                BatcherError(
                    f"act_batch returned {len(steps)} step(s) for {len(active)} request(s)"
                ),
            )
            return
        for request, step in zip(active, steps):
            request.step = step
            request.event.set()

    def _fallback(self, active: Sequence[_Request]) -> None:
        with self._stats_lock:
            self._stats.fallbacks += len(active)
        for request in active:
            if request.cancelled.is_set():
                continue
            try:
                request.step = self.policy.act(request.observation, hidden=request.hidden)
            except BaseException as exc:  # noqa: BLE001 - one bad frame only
                request.error = exc
            finally:
                request.event.set()

    @staticmethod
    def _fail_batch(batch: Sequence[_Request], error: BaseException) -> None:
        for request in batch:
            if request.cancelled.is_set():
                continue
            request.error = error
            request.event.set()

    def _fail_queued(self, error: BaseException) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            if item is _SENTINEL:
                continue
            if item.cancelled.is_set():
                continue
            item.error = error
            item.event.set()

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        """Stop the server, failing every still-pending request.  Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(_SENTINEL)
        self._thread.join(max(1.0, self.timeout_s + 5.0))
        if self._thread.is_alive():
            raise BatcherError(
                "the inference batcher did not stop; refusing to continue while a forward "
                "may still be using the model"
            )

    def snapshot(self, *, reset: bool = False) -> BatchingStats:
        """A consistent copy of the counters, optionally resetting them."""
        with self._stats_lock:
            stats = dataclasses.replace(self._stats)
            if reset:
                self._stats = BatchingStats()
        return stats

    def __enter__(self) -> "BatchedPolicyServer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
