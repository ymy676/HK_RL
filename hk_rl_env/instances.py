"""Per-instance configuration, mock multi-instance workers and isolation checks.

Each worker owns one :class:`~hk_rl_env.envs.HollowKnightEnv` with its own instance id,
state source, action client, frame sequence, request-id counter, episode state and
diagnostics.  Nothing is shared between workers: no module-level mutable state, no
shared transport, no shared reward baseline.

Failure isolation is a property of the design, not an accident: a worker catches its own
exceptions, records them, and stops; the manager never propagates one worker's failure
into another's loop.

These workers are **mock** workers.  They prove the isolation design under test; they do
not prove anything about isolating several real Hollow Knight processes, which was not
attempted (see the final report).
"""

from __future__ import annotations

import logging
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .action.spec import ACTION_BUTTONS
from .config import EnvConfig, InstanceConfig, Mode
from .envs.hk_env import HollowKnightEnv
from .envs.hk_env import build_action_client, build_state_source

__all__ = ["InstanceWorker", "MultiInstanceManager", "WorkerSnapshot", "build_env"]

LOG = logging.getLogger("hk_rl_env.instances")


def _button_vector(*tokens: str) -> tuple[int, ...]:
    """A length-:data:`ACTION_DIM` vector with the named buttons set."""
    return tuple(1 if token in tokens else 0 for token in ACTION_BUTTONS)


#: A deterministic palette of representative action vectors for the default worker
#: action stream: one button at a time plus a couple of combinations.
_DEFAULT_ACTIONS: tuple[tuple[int, ...], ...] = (
    _button_vector(),
    _button_vector("left"),
    _button_vector("right"),
    _button_vector("up"),
    _button_vector("down"),
    _button_vector("jump"),
    _button_vector("attack"),
    _button_vector("jump", "attack"),
)


def build_env(config: EnvConfig) -> HollowKnightEnv:
    """Build one environment from an :class:`EnvConfig`."""
    config.validate()
    source = build_state_source(config)
    client = build_action_client(config)
    return HollowKnightEnv(config, state_source=source, action_client=client)


@dataclass
class WorkerSnapshot:
    """A point-in-time view of one worker."""

    instance_id: str
    status: str
    steps: int = 0
    episodes: int = 0
    last_reward: float = 0.0
    cumulative_reward: float = 0.0
    last_frame_id: int | None = None
    last_request_id: int | None = None
    error: str | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "status": self.status,
            "steps": self.steps,
            "episodes": self.episodes,
            "last_reward": self.last_reward,
            "cumulative_reward": self.cumulative_reward,
            "last_frame_id": self.last_frame_id,
            "last_request_id": self.last_request_id,
            "error": self.error,
            "diagnostics": dict(self.diagnostics),
        }


class InstanceWorker:
    """One environment driven on its own thread.

    Parameters
    ----------
    action_selector:
        ``(step_index, worker) -> action vector``.  Defaults to a deterministic
        round-robin over a palette of representative action vectors seeded by the
        instance, so two workers produce different-but-reproducible action streams.
    """

    def __init__(
        self,
        config: EnvConfig,
        *,
        env: HollowKnightEnv | None = None,
        action_selector: Callable[[int, "InstanceWorker"], Sequence[int]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.env = env if env is not None else build_env(config)
        self.instance_id = config.instance_id
        self._clock = clock
        self._sleep = sleep
        self._action_selector = action_selector or self._default_action
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self.status = "created"
        self.steps = 0
        self.episodes = 0
        self.cumulative_reward = 0.0
        self.last_reward = 0.0
        self.last_frame_id: int | None = None
        self.last_request_id: int | None = None
        self.error: str | None = None

    def _default_action(self, step: int, worker: "InstanceWorker") -> tuple[int, ...]:
        # zlib.crc32 rather than the built-in hash: Python randomises string hashing per
        # process, and a worker's action stream must be reproducible across runs.
        palette = len(_DEFAULT_ACTIONS)
        offset = zlib.crc32(worker.instance_id.encode("utf-8")) % palette
        return _DEFAULT_ACTIONS[(offset + step) % palette]

    # ------------------------------------------------------------------ control
    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        _obs, info = self.env.reset(seed=seed if seed is not None else self.config.seed)
        with self._lock:
            self.status = "running"
            self.episodes += 1
            self.last_frame_id = info.get("frame_id")
        return info

    def run_steps(self, count: int) -> WorkerSnapshot:
        """Run ``count`` steps.  Records any failure instead of raising."""
        if self.status == "created":
            self.reset()
        for step in range(count):
            if self._stop_event.is_set():
                with self._lock:
                    self.status = "stopped"
                break
            try:
                action = self._action_selector(step, self)
                _obs, reward, terminated, truncated, info = self.env.step(action)
            except Exception as exc:  # noqa: BLE001 - a worker failure is data, not a crash
                with self._lock:
                    self.status = "failed"
                    self.error = f"{type(exc).__name__}: {exc}"
                LOG.error("worker %s failed at step %d: %s", self.instance_id, step, exc)
                break
            with self._lock:
                self.steps += 1
                self.last_reward = float(reward)
                self.cumulative_reward += float(reward)
                self.last_frame_id = info.get("frame_id")
                self.last_request_id = (info.get("action") or {}).get("request_id")
                if terminated or truncated:
                    self.episodes += 1
                    try:
                        self.env.reset()
                    except Exception as exc:  # noqa: BLE001
                        self.status = "failed"
                        self.error = f"reset after episode failed: {exc}"
                        break
        with self._lock:
            if self.status == "running":
                self.status = "idle"
        return self.snapshot()

    def start(self, *, steps: int | None = None) -> None:
        """Run in a background thread (``steps`` None means until stopped)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def loop() -> None:
            remaining = steps
            while not self._stop_event.is_set():
                chunk = 1 if remaining is None else min(10, remaining)
                if chunk <= 0:
                    break
                self.run_steps(chunk)
                if remaining is not None:
                    remaining -= chunk
                    if remaining <= 0:
                        break
                if self.status == "failed":
                    break
                self._sleep(0.0)

        self._thread = threading.Thread(target=loop, name=f"hk-worker-{self.instance_id}", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        with self._lock:
            if self.status != "failed":
                self.status = "stopped"

    def join(self, timeout: float = 5.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def close(self) -> None:
        self.stop()
        try:
            self.env.close()
        except Exception as exc:  # noqa: BLE001 - close must not raise
            LOG.debug("worker %s close failed: %s", self.instance_id, exc)

    # ------------------------------------------------------------------ queries
    def snapshot(self) -> WorkerSnapshot:
        with self._lock:
            return WorkerSnapshot(
                instance_id=self.instance_id,
                status=self.status,
                steps=self.steps,
                episodes=self.episodes,
                last_reward=self.last_reward,
                cumulative_reward=self.cumulative_reward,
                last_frame_id=self.last_frame_id,
                last_request_id=self.last_request_id,
                error=self.error,
                diagnostics=self.env.diagnostics(),
            )

    def __enter__(self) -> "InstanceWorker":
        self.reset()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class MultiInstanceManager:
    """Builds and drives several independent workers from one configuration."""

    def __init__(
        self,
        instance_config: InstanceConfig,
        *,
        env_factory: Callable[[EnvConfig], HollowKnightEnv] = build_env,
    ) -> None:
        instance_config.validate()
        self.instance_config = instance_config
        self._env_factory = env_factory
        self.workers: dict[str, InstanceWorker] = {}

    def build(self) -> dict[str, InstanceWorker]:
        for config in self.instance_config.instances:
            if config.instance_id in self.workers:
                raise ValueError(f"duplicate instance id {config.instance_id!r}")
            self.workers[config.instance_id] = InstanceWorker(config, env=self._env_factory(config))
        return self.workers

    def run(self, steps_per_worker: int = 10) -> dict[str, WorkerSnapshot]:
        if not self.workers:
            self.build()
        return {iid: worker.run_steps(steps_per_worker) for iid, worker in self.workers.items()}

    def run_concurrently(self, steps_per_worker: int = 10, timeout: float = 10.0) -> dict[str, WorkerSnapshot]:
        """Run every worker on its own thread, then collect snapshots."""
        if not self.workers:
            self.build()
        for worker in self.workers.values():
            worker.start(steps=steps_per_worker)
        for worker in self.workers.values():
            worker.join(timeout=timeout)
        return {iid: worker.snapshot() for iid, worker in self.workers.items()}

    def snapshots(self) -> dict[str, WorkerSnapshot]:
        return {iid: worker.snapshot() for iid, worker in self.workers.items()}

    def close(self) -> None:
        for worker in self.workers.values():
            worker.close()
        self.workers.clear()

    def __enter__(self) -> "MultiInstanceManager":
        self.build()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def make_mock_instance_configs(
    count: int,
    *,
    base_seed: int = 0,
    mode: Mode = Mode.MOCK,
    **env_kwargs: Any,
) -> InstanceConfig:
    """Helper that builds ``count`` distinct mock instances for tests and examples."""
    instances: Sequence[EnvConfig] = tuple(
        EnvConfig(
            instance_id=f"mock_{index}",
            mode=mode,
            seed=base_seed + index,
            log_level="WARNING",
            **env_kwargs,
        )
        for index in range(count)
    )
    config = InstanceConfig(instances=instances)
    config.validate()
    return config
