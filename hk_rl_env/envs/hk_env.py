"""The Gymnasium environment.

``HollowKnightEnv`` wires the pipeline together and nothing else:

    state source -> reader -> parser -> validator -> observation builder
                 -> action client -> transport -> (game side, in live mode)
                 -> reward -> episode tracker -> diagnostics

It exposes the standard Gymnasium API -- ``reset(seed, options)`` returning
``(observation, info)`` and ``step(action)`` returning
``(observation, reward, terminated, truncated, info)`` -- and is independent of any
future model.

Modes are never switched implicitly.  In particular, live mode with a missing or
unreachable action endpoint raises :class:`LiveIntegrationUnavailable` immediately; it
never falls back to mock state, to simulated keystrokes, or to a silent no-op.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping

import numpy as np
from gymnasium import Env, spaces

from ..action.client import ActionClientError, GameActionClient
from ..action.protocol import AckStatus
from ..action.spec import ACTION_DIM, ResolvedAction, action_mask, resolve_action
from ..action.transports import build_transport
from ..config import EnvConfig, Mode, OnStateTimeout
from ..diagnostics import RateLimitedLogger, configure_logging, get_logger
from ..observation.builder import ObservationBuilder
from ..state.schema import ReaderHealth, StateEnvelope
from ..state.reader import LatestRead
from ..state.sources import (
    JsonlFileStateSource,
    MockOptions,
    MockStateSource,
    ReplayStateSource,
    StateSource,
    StateSourceError,
)
from .episode import EpisodeSignals, EpisodeTracker
from .reward import RewardCalculator

__all__ = [
    "HollowKnightEnv",
    "LiveIntegrationUnavailable",
    "ClosedEnvironmentError",
    "StateTimeoutError",
    "ResetFailed",
    "build_state_source",
    "build_action_client",
]

LOG = get_logger("envs.hk_env")


class LiveIntegrationUnavailable(RuntimeError):
    """Live mode was requested but its integration is missing or unreachable.

    Raised eagerly, with a message naming exactly what is missing, rather than degrading
    into a different mode.
    """


class ClosedEnvironmentError(RuntimeError):
    """``reset``/``step`` was called after ``close``."""


class StateTimeoutError(RuntimeError):
    """No fresh observation arrived, and ``on_state_timeout`` is ``raise``."""


class ResetFailed(RuntimeError):
    """A configured fight restart did not reach a live fight.

    Raised by :meth:`HollowKnightEnv.reset` when ``reset.on_failure`` is ``raise`` (the
    default).  The message names the target scene, the failure code the receiver gave and
    the phases that were reached, so a failure says *where* it stopped: ``unknown_boss_scene``
    is a bad scene name, ``hero_not_ready`` is the game being stuck in a transition, and so
    on.  Nothing here retries or falls back -- a fight that did not start is not something
    to quietly paper over.
    """


#: ``want`` for the non-blocking drain in :meth:`HollowKnightEnv._first_envelope_after`.
#: A ``timeout_s`` of 0 makes ``read`` return immediately whatever it has, capped by this;
#: the live reader caps a single poll of its own accord, so a large value means "everything
#: available now" without depending on any source treating ``want=0`` as "no cap".
_DRAIN_AVAILABLE = 1 << 20


def build_state_source(config: EnvConfig, *, instance_id: str | None = None) -> StateSource:
    """Construct the state source for a configuration's mode."""
    iid = instance_id or config.instance_id
    if config.mode is Mode.MOCK:
        return MockStateSource(
            MockOptions.from_mapping(config.options.get("mock")),
            seed=config.seed,
            instance_id=iid,
        )
    if config.mode is Mode.REPLAY:
        if not config.state_source_path:
            raise StateSourceError("replay mode requires state_source_path")
        return ReplayStateSource(
            config.state_source_path,
            config.reader,
            max_records=int(config.options.get("max_replay_records", 200_000)),
            start_index=int(config.options.get("start_index", 0)),
        )
    if config.mode is Mode.LIVE:
        if not config.state_source_path:
            raise LiveIntegrationUnavailable(
                "live mode requires state_source_path (the mod's rl_state.jsonl)"
            )
        return JsonlFileStateSource(config.state_source_path, config.reader)
    raise LiveIntegrationUnavailable(f"unknown mode {config.mode!r}")


def build_action_client(config: EnvConfig, *, instance_id: str | None = None) -> GameActionClient:
    """Construct the action client for a configuration.

    In live mode this opens the transport, so a missing endpoint fails here rather than
    at the first ``step``.
    """
    iid = instance_id or config.instance_id
    transport = build_transport(
        config.action_transport,
        config.action_endpoint,
        mock_options=config.options.get("mock_transport"),
    )
    client = GameActionClient(iid, transport, config.action)
    client.open()
    return client


class HollowKnightEnv(Env):
    """Structured-state Hollow Knight environment."""

    metadata = {"render_modes": [], "render_fps": 20}

    def __init__(
        self,
        config: EnvConfig | None = None,
        *,
        state_source: StateSource | None = None,
        action_client: GameActionClient | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__()
        self.config = config or EnvConfig()
        self.config.validate()
        configure_logging(self.config.log_level)
        self._clock = clock
        self._sleep = sleep
        self._rate_limited = RateLimitedLogger(LOG, interval_s=1.0, clock=clock)

        # ---------------------------------------------------------- observation
        self.builder = ObservationBuilder(self.config.observation)
        # Named ``observation_spec``, not ``spec``: ``gymnasium.Env.spec`` is the
        # registry entry for the environment and must not be shadowed.
        self.observation_spec = self.builder.spec
        self.observation_space: spaces.Dict = self.observation_spec.observation_space()

        # --------------------------------------------------------------- actions
        # One independent binary key per button token (see action.spec.ACTION_BUTTONS).
        self.action_space: spaces.MultiBinary = spaces.MultiBinary(ACTION_DIM)

        # ------------------------------------------------------- state / actions
        self.state_source: StateSource = state_source or build_state_source(self.config)
        self.action_client: GameActionClient = action_client or build_action_client(self.config)

        # Decision pacing.  The producer samples at its own rate; the policy does not have
        # to decide that often.  ``_next_decision_ts`` is a target on the same clock the
        # frames carry (the producer's ``timestamp``), so the cadence follows game time,
        # not wall time: a suspended or loading game does not earn a burst of decisions
        # when it resumes.
        #
        # ``decisions_per_second`` is per *game* second, and that clock runs
        # ``episode.game_speed`` times faster than the producer's own (``Time.timeScale``
        # in the receiver).  Converting here keeps the policy's game-time cadence, and
        # therefore the whole learning problem, identical whether the game runs at 1x or
        # 3x -- only wall-clock throughput changes.
        rate = self.config.episode.decisions_per_second
        effective_rate = rate * self.config.episode.game_speed
        self._decision_interval_s = (1.0 / effective_rate) if effective_rate > 0 else 0.0
        self._next_decision_ts: float | None = None

        # ------------------------------------------------------- reward/episode
        self.reward_calculator = RewardCalculator(self.config.reward, self.config.action)
        self.episode_tracker = EpisodeTracker(self.config.episode)

        # ---------------------------------------------------------------- state
        self._closed = False
        self._started = False
        self._episode_step = 0
        self._episode_index = 0
        self._resets_done = 0
        self._episode_start = clock()
        self._last_envelope: StateEnvelope | None = None
        self._last_observation: dict[str, np.ndarray] | None = None
        self._last_info: dict[str, Any] = {}
        self._seed: int | None = self.config.seed
        self._truncation_warned = False
        self._worker_error: str | None = None

    # ------------------------------------------------------------------ helpers
    @property
    def mode(self) -> Mode:
        return self.config.mode

    @property
    def instance_id(self) -> str:
        return self.config.instance_id

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def episode_step(self) -> int:
        return self._episode_step

    def action_mask(self) -> list[int]:
        """The *action* mask (see :func:`hk_rl_env.action.spec.action_mask`).

        One entry per button bit, distinct from the observation entity masks, which mark
        padding.
        """
        state = self._last_envelope.canonical if self._last_envelope is not None else None
        return action_mask(
            state,
            mask_unavailable=bool(self.config.options.get("mask_unavailable_actions", False)),
        )

    # -------------------------------------------------------------------- reset
    def reset(self, *, seed: int | None = None, options: Mapping[str, Any] | None = None):
        """Start a new episode and return ``(observation, info)``.

        Reproducibility: in mock mode a seed fully determines the synthetic trajectory.
        In replay mode the trajectory is the file, so a seed changes nothing.  In live
        mode there is no reproducible reset -- the game is the source of truth -- and the
        environment simply starts tailing from the current position.

        When ``reset.enabled`` is set, a reset also **restarts the boss fight**: it releases
        the held buttons, reloads the configured arena (in place when the knight is already
        there), and returns only once the configured fight is live.  See
        :class:`~hk_rl_env.config.ResetConfig`.
        """
        if self._closed:
            raise ClosedEnvironmentError("reset() called after close()")

        if seed is not None:
            self._seed = seed
        if seed is not None or not self._started:
            super().reset(seed=self._seed)

        self._episode_index += 1
        self._episode_step = 0
        self._episode_start = self._clock()
        self.reward_calculator.reset()
        self.episode_tracker.reset()
        self._rate_limited.reset()
        self._truncation_warned = False

        if isinstance(self.state_source, MockStateSource):
            self.state_source.reset(seed=self._seed)
        elif isinstance(self.state_source, ReplayStateSource):
            self.state_source.seek(int(self.config.options.get("start_index", 0)))
        if not self._started:
            self.state_source.start()
            self._started = True

        # Best-effort release so no button is left held from a previous episode.
        try:
            self.action_client.release_all(reason="episode_reset")
        except ActionClientError as exc:  # pragma: no cover - defensive
            LOG.debug("release on reset failed: %s", exc)

        # Restarting the fight is what makes this a real episode boundary rather than
        # "wherever the game happened to be".  Off unless configured.
        fight_reset = self._restart_fight_if_configured()

        if fight_reset is not None and fight_reset["ok"] and fight_reset["frame_id"] is not None:
            envelope, barrier_held = self._first_envelope_after(int(fight_reset["frame_id"]))
            fight_reset["observation_barrier"] = "held" if barrier_held else "missed"
        else:
            envelope = self._first_envelope()

        self._last_envelope = envelope
        self._next_decision_ts = None
        self.episode_tracker.observe_reset(
            envelope.signals if envelope is not None else {},
            envelope.canonical if envelope is not None else None,
        )
        self.reward_calculator.prime(envelope.canonical if envelope else None)

        observation = self._build_observation(envelope)
        info = self._build_info(
            envelope,
            fresh=envelope is not None,
            reward=None,
            signals=EpisodeSignals(),
            action_info={"submitted": None, "reason": "reset"},
            extra={
                "episode_index": self._episode_index,
                "reset": True,
                "fight_reset": fight_reset,
            },
        )
        self._last_observation = observation
        self._last_info = info
        return observation, info

    # ------------------------------------------------------------- fight restarts
    def _restart_fight_if_configured(self) -> dict[str, Any] | None:
        """Restart the boss fight when configured to, and only then.

        The first reset of a run may *attach* instead of restarting (see
        :class:`~hk_rl_env.config.ResetConfig`): releasing the keys and adopting whatever
        the game is already doing is what the reference project does on its first call, and
        it is the only sane thing to do when the game may already be sitting in a fight.
        """
        cfg = self.config.reset
        self._resets_done += 1
        if not cfg.enabled:
            return None
        if self._resets_done == 1 and cfg.first_reset == "attach":
            LOG.info(
                "instance %s: first reset attaches to the game's current state "
                "(reset.first_reset='attach'); later resets restart the fight",
                self.instance_id,
            )
            return None
        return self._reset_fight()

    def _reset_fight(self) -> dict[str, Any]:
        """End the current boss fight and start the configured one.  Blocking.

        The receiver reports each phase it reaches, so the returned record carries the
        phase trail as well as the verdict: a failure says *where* it stopped, not just
        that it did.
        """
        cfg = self.config.reset
        record: dict[str, Any] = {
            "enabled": True,
            "scene": cfg.boss_scene,
            "level": cfg.level,
            "request_id": None,
            "ok": False,
            "reason": None,
            "phases": [],
            "frame_id": None,
            "stage": None,
            "observation_barrier": None,
        }

        try:
            handle = self.action_client.send_reset(
                cfg.boss_scene, level=cfg.level, timeout_ms=cfg.receiver_timeout_ms
            )
        except ActionClientError as exc:
            record["reason"] = f"send_failed: {exc}"
            return self._reset_failure(record)

        record["request_id"] = handle.request_id
        ok, reason = self.action_client.wait_for_reset(handle.request_id, timeout=cfg.timeout_s)
        if not ok and not handle.acks and handle.error:
            # The command never reached the game at all.  Saying so is more useful than the
            # generic reason, which cannot tell a dead socket from a refused fight.
            reason = f"send_failed: {handle.error}"
        record["ok"] = ok
        record["reason"] = reason
        record["stage"] = handle.stage.value
        record["phases"] = [
            ack.detail for ack in handle.acks if ack.status is AckStatus.PROGRESS
        ]
        # The completing ack carries the game's own frame counter, which is the same
        # quantity the producer writes as ``frame_id``.  It is what makes the first
        # observation of the episode provably belong to the new fight.
        record["frame_id"] = next(
            (ack.frame_id for ack in reversed(handle.acks) if ack.frame_id is not None), None
        )

        if not ok:
            return self._reset_failure(record)

        # DEBUG, not INFO: with a damage-triggered reset this fires every fight, and the
        # full record (request id, phases, frame id, barrier) is already returned in
        # ``info['reset']`` for anyone who needs it.  Training output is the trainer's
        # progress line and its metrics, not a restart notice per episode.
        LOG.debug(
            "instance %s: fight restarted (request %s -> '%s'; phases: %s)",
            self.instance_id,
            handle.request_id,
            cfg.boss_scene,
            " -> ".join(record["phases"]) or "none",
        )
        return record

    def _reset_failure(self, record: dict[str, Any]) -> dict[str, Any]:
        message = (
            f"instance {self.instance_id}: could not start a fight in "
            f"{record['scene']!r} (reason: {record['reason']}; "
            f"phases reached: {' -> '.join(record['phases']) or 'none'})"
        )
        if self.config.reset.on_failure == "raise":
            raise ResetFailed(message)
        LOG.warning("%s -- continuing with whatever frames the game produces", message)
        return record

    def _first_envelope(self) -> StateEnvelope | None:
        """Obtain the initial observation, waiting briefly in live mode only."""
        if isinstance(self.state_source, (MockStateSource, ReplayStateSource)):
            frames = self.state_source.read(want=1)
            return frames[0] if frames else None
        frames = self.state_source.read(
            timeout_s=self.config.episode.step_timeout_s, want=1
        )
        return frames[0] if frames else None

    def _first_envelope_after(self, frame_id: int) -> tuple[StateEnvelope | None, bool]:
        """The first frame belonging to the *new* fight, and whether the barrier held.

        A reset's completing ack carries the game's ``Time.frameCount``, the same quantity
        the producer writes as ``frame_id``.  Waiting for a strictly greater ``frame_id``
        therefore proves the observation is from after the fight went live -- and it does
        so without the producer having to emit a scene field, which it does not.
        """
        if isinstance(self.state_source, (MockStateSource, ReplayStateSource)):
            # Neither has a game to restart, so there is no barrier to hold.
            return self._first_envelope(), True

        # Take what is already buffered first.  Reading it up front matters for the miss
        # path below: the reader advances past every frame it returns, so filtering inside
        # the source and then re-reading would leave nothing to fall back to.
        buffered = list(self.state_source.read(want=_DRAIN_AVAILABLE))
        for envelope in buffered:
            if self._frame_is_after(envelope, frame_id):
                return envelope, True

        frames = self.state_source.read(
            timeout_s=self.config.episode.step_timeout_s,
            want=1,
            predicate=lambda env: self._frame_is_after(env, frame_id),
        )
        if frames:
            return frames[0], True

        # The barrier missed: attach to the newest frame we actually saw rather than
        # fabricating one -- but say so, because a silently stale first observation is
        # exactly the sort of plausible-looking lie the state pipeline refuses to tell.
        self._rate_limited.warning(
            f"reset_barrier.{self.instance_id}",
            "instance %s: no frame newer than %s arrived within %.3fs after the fight "
            "restarted; attaching to an earlier frame",
            self.instance_id,
            frame_id,
            self.config.episode.step_timeout_s,
        )
        if buffered:
            return buffered[-1], False
        return self._first_envelope(), False

    @staticmethod
    def _frame_is_after(envelope: StateEnvelope, frame_id: int) -> bool:
        current = envelope.canonical.frame_id
        return current is not None and current > frame_id

    # --------------------------------------------------------------------- step
    def step(self, action: Any):
        """Apply ``action``, advance to the next observation, and score the transition."""
        if self._closed:
            raise ClosedEnvironmentError("step() called after close()")
        if not self._started:
            self.reset()

        # 1. Validate the action before anything is transmitted.
        resolved = resolve_action(action, self.config.action)

        previous_envelope = self._last_envelope

        # 2. Tell the state source which action is being applied (mock mode uses this to
        #    make outcomes depend on the action; file-based sources ignore it).
        self.state_source.note_action(resolved.buttons)

        # 3. Submit the command.
        action_info, _handle = self._submit(resolved, previous_envelope)

        # 4. Advance the state.
        envelope, fresh = self._advance(previous_envelope)

        # 5-8. Score the transition and build the observation.
        return self._complete_step(resolved, action_info, previous_envelope, envelope, fresh)

    def _complete_step(
        self,
        resolved: ResolvedAction,
        action_info: dict[str, Any],
        previous_envelope: StateEnvelope | None,
        envelope: StateEnvelope | None,
        fresh: bool,
    ):
        """Steps 5-8 of :meth:`step`, shared with the tick collector's split loop.

        The state has already advanced (or, in tick mode, the next decision frame has
        already been read).  ``previous_envelope`` is the frame the action was chosen
        from -- ``self._last_envelope`` as it stood before this method replaces it -- so
        the reward, the episode verdict and the promotion all measure the same interval
        ``step()`` measured before the split.
        """
        previous_state = previous_envelope.canonical if previous_envelope is not None else None

        # 5. Promote the command to ``observed`` only when a genuinely newer frame was
        #    read -- never merely because a message was transmitted.
        if fresh and envelope is not None and action_info.get("request_id") is not None:
            frame_id = envelope.canonical.frame_id
            if self.action_client.mark_observed(action_info["request_id"], frame_id):
                action_info["stage"] = "observed"
                action_info["observed_frame_id"] = frame_id

        current_state = envelope.canonical if envelope is not None else previous_state

        # 6. Reward.
        breakdown = self.reward_calculator.compute(
            current_state,
            previous=previous_state,
            action_buttons=resolved.buttons,
            fresh_observation=fresh,
            action_failed=bool(action_info.get("failed")),
        )

        # 7. Episode verdict.
        self._episode_step += 1
        signals = self.episode_tracker.update(
            step_count=self._episode_step,
            elapsed_s=self._clock() - self._episode_start,
            current=current_state,
            previous=previous_state,
            signals=(envelope.signals if envelope is not None else {}),
            fresh_observation=fresh,
            # Replay ends when the file can no longer yield a frame -- not merely because
            # the last frame has just been consumed.
            replay_exhausted=bool(isinstance(self.state_source, ReplayStateSource) and not fresh),
        )

        # A kill reported by the producer's explicit ``boss_defeated`` field must pay the
        # defeat weight even when the boss bucket has not left ``bosses[]`` yet.  The episode
        # ends on that field, so the derived "last HP reached zero, then disappeared" rule
        # never sees the disappearance.  When the derived rule already paid, this is a no-op.
        if signals.boss_defeated and breakdown.boss_defeat == 0.0:
            weight = float(getattr(self.reward_calculator.config, "boss_defeat_weight", 0.0))
            if weight:
                breakdown.boss_defeat = weight
                breakdown.raw["boss_defeat"] = 1.0

        # 8. Observation.
        observation = self._build_observation(envelope)
        info = self._build_info(
            envelope,
            fresh=fresh,
            reward=breakdown,
            signals=signals,
            action_info=action_info,
            extra={"episode_index": self._episode_index, "reset": False, "fight_reset": None},
        )

        if envelope is not None:
            self._last_envelope = envelope
        self._last_observation = observation
        self._last_info = info
        return observation, breakdown.total, signals.terminated, signals.truncated, info

    # ------------------------------------------------------------------ internals
    def _submit(
        self,
        resolved: ResolvedAction,
        previous_envelope: StateEnvelope | None,
        *,
        wait_ack: bool = True,
    ) -> tuple[dict[str, Any], Any]:
        """Transmit one resolved action.  Returns ``(info, handle)``.

        ``wait_ack=False`` is for the tick collector: it sends every ready instance's
        action first and drains the acknowledgements once for the whole batch, so one
        instance's ack cannot stall the loop.  The returned ``info`` then carries whatever
        the handle has seen so far; :meth:`refresh_action_info` updates it after the pump.
        """
        info: dict[str, Any] = {
            "submitted": resolved.name,
            "action": list(resolved.vector),
            "buttons": list(resolved.buttons),
            "inputs": list(resolved.inputs),
            "request_id": None,
            "stage": "created",
            "ack_status": None,
            "acked": False,
            "timed_out": False,
            "failed": False,
            "observation_frame_id": previous_envelope.canonical.frame_id if previous_envelope else None,
        }
        try:
            handle = self.action_client.send_action(
                resolved.vector,
                resolved.buttons,
                inputs=resolved.inputs,
                observation_frame_id=info["observation_frame_id"],
            )
        except ActionClientError as exc:
            info["failed"] = True
            info["error"] = str(exc)
            LOG.warning("action submission failed for %s: %s", self.instance_id, exc)
            return info, None

        info["request_id"] = handle.request_id
        if wait_ack:
            self.action_client.receive_ack(handle.request_id)
        return self.refresh_action_info(info, handle), handle

    @staticmethod
    def refresh_action_info(info: dict[str, Any], handle: Any) -> dict[str, Any]:
        """Copy the handle's current lifecycle into ``info`` (see :meth:`_submit`)."""
        ack = handle.acks[-1] if handle is not None and handle.acks else None
        if ack is not None:
            info["ack_status"] = ack.status.value
            info["acked"] = True
            info["detail"] = ack.detail
        if handle is not None:
            info["stage"] = handle.stage.value
            info["timed_out"] = handle.timed_out
            info["failed"] = handle.stage.value in ("failed", "rejected")
            if handle.error:
                info["error"] = handle.error
        return info

    def _advance(self, previous_envelope: StateEnvelope | None) -> tuple[StateEnvelope | None, bool]:
        """Read the next observation, honouring the configured timeout policy."""
        if isinstance(self.state_source, (MockStateSource, ReplayStateSource)):
            frames = self.state_source.read(want=1)
        elif self._decision_interval_s > 0.0:
            frames = self._read_until_decision_due(previous_envelope)
        else:
            frames = self.state_source.read(
                timeout_s=self.config.episode.step_timeout_s,
                want=1,
                predicate=lambda env: self._is_newer(previous_envelope, env),
            )

        frames = [f for f in frames if self._is_newer(previous_envelope, f)]
        if frames:
            self._note_decision(frames[-1])
            return frames[-1], True

        # No fresh frame: apply the documented policy.  The previous observation may be
        # returned, but never silently as if it were new -- ``observation_is_new`` and
        # ``stale`` in ``info`` say so explicitly.
        policy = self.config.episode.on_state_timeout
        if policy is OnStateTimeout.RAISE:
            raise StateTimeoutError(
                f"instance {self.instance_id}: no fresh observation within "
                f"{self.config.episode.step_timeout_s}s"
            )
        self._rate_limited.warning(
            f"state_timeout.{self.instance_id}",
            "instance %s: no fresh observation within %.3fs (health=%s, age=%.3fs)",
            self.instance_id,
            self.config.episode.step_timeout_s,
            self.state_source.health().value,
            self.state_source.age_s(),
        )
        return None, False

    # ----------------------------------------------------------------- pacing
    def _read_until_decision_due(self, previous_envelope: StateEnvelope | None) -> list:
        """Read frames until one lands on the decision schedule; return it alone.

        The frames read on the way are consumed and dropped on purpose.  They are not lost
        data: the observation, the reward deltas and the episode verdict are all computed
        between *decision* frames, so a skipped frame contributed nothing but wall time.
        The read is still bounded by ``episode.step_timeout_s``; if frames stop arriving
        the newest one seen is returned (and reported as fresh) rather than turning a slow
        producer into a stale step.
        """
        deadline = self._clock() + self.config.episode.step_timeout_s
        newest = None
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            frames = self.state_source.read(
                timeout_s=remaining,
                want=1,
                predicate=lambda env: self._is_newer(previous_envelope, env),
            )
            frames = [f for f in frames if self._is_newer(previous_envelope, f)]
            if not frames:
                break
            newest = frames[-1]
            if self._decision_due(newest):
                return [newest]
        return [newest] if newest is not None else []

    def _decision_clock(self, envelope: StateEnvelope) -> float | None:
        """The frame's own game time, or ``None`` when it carries none."""
        return envelope.canonical.timestamp

    def _decision_due(self, envelope: StateEnvelope) -> bool:
        if self._next_decision_ts is None:
            return True
        now = self._decision_clock(envelope)
        return now is None or now >= self._next_decision_ts

    def _note_decision(self, envelope: StateEnvelope) -> None:
        """Advance the decision schedule after acting on ``envelope``.

        The target advances by exactly one interval from the *previous target*, not from
        the frame that satisfied it.  At 40 Hz frames and 9 decisions/s the frame grid
        cannot hit 1/9 s evenly, so a schedule anchored on the last decision would round
        every interval up to 0.125 s and run at 8 Hz instead.  Anchoring on the target
        keeps the long-run average at the requested rate, alternating four- and five-frame
        gaps.  A game that stalled (the target fell behind the frame clock) re-phases
        instead of firing a catch-up burst.
        """
        if self._decision_interval_s <= 0.0:
            return
        now = self._decision_clock(envelope)
        if now is None:
            return
        if self._next_decision_ts is None:
            self._next_decision_ts = now + self._decision_interval_s
            return
        self._next_decision_ts += self._decision_interval_s
        if self._next_decision_ts <= now:
            self._next_decision_ts = now + self._decision_interval_s

    # ------------------------------------------------------------- tick interface
    #: The tick collector (``training.collector`` with ``sampling.tick_mode``) drives every
    #: environment from **one thread at a fixed wall-clock rate**.  It reads the newest frame
    #: without blocking, batches inference for every ready instance, submits the actions, and
    #: scores each transition when the *next* decision frame arrives.  That is the same
    #: sequence ``step()`` performs; these methods are only the seams that let the caller
    #: place a batch forward between reading the frame and scoring the previous action.
    #: Nothing here changes what a decision is, which frames are fresh, or how reward and
    #: the episode verdict are computed -- ``step()`` itself is implemented in terms of them.

    def latest_read(self) -> LatestRead:
        """The newest frame available now, without waiting (see ``StateSource.read_latest``)."""
        return self.state_source.read_latest()

    def is_newer(self, envelope: StateEnvelope | None) -> bool:
        """True when ``envelope`` is younger than the last frame this environment used."""
        return envelope is not None and self._is_newer(self._last_envelope, envelope)

    def decision_due(self, envelope: StateEnvelope) -> bool:
        """True when ``envelope`` lands on the configured decision schedule."""
        return self._decision_due(envelope)

    def note_decision(self, envelope: StateEnvelope) -> None:
        """Advance the decision schedule after accepting ``envelope`` as a decision frame."""
        self._note_decision(envelope)

    def adopt_decision_frame(self, envelope: StateEnvelope) -> None:
        """Make ``envelope`` the frame the next submitted action acts from.

        In tick mode an action is chosen from the newest frame and submitted at that frame,
        so that frame -- not the previous decision frame -- is the baseline the next reward
        measures from.  ``step()`` gets this for free because the action is chosen from the
        frame the previous ``step`` returned.
        """
        self._last_envelope = envelope
        self._last_observation = None

    def build_observation(self, envelope: StateEnvelope | None) -> dict[str, np.ndarray]:
        """The observation for ``envelope``, without touching the step bookkeeping."""
        return self._build_observation(envelope)

    def data_age_s(self) -> float:
        """Seconds since this environment's source last produced a fresh frame."""
        return float(self.state_source.age_s())

    def submit_action(
        self, action: Any, *, wait_ack: bool = True
    ) -> tuple[ResolvedAction, dict[str, Any], Any]:
        """Resolve and transmit one action **without advancing the state**.

        Returns ``(resolved, info, handle)``.  The companion is :meth:`complete_step`, which
        scores the transition once the next decision frame has been read.  The action is
        level-based, so between the two calls the game simply keeps holding it -- there is
        no window in which the previous action has been released.
        """
        if self._closed:
            raise ClosedEnvironmentError("submit_action() called after close()")
        if not self._started:
            raise RuntimeError(
                f"instance {self.instance_id}: submit_action() called before reset()"
            )
        resolved = resolve_action(action, self.config.action)
        self.state_source.note_action(resolved.buttons)
        info, handle = self._submit(resolved, self._last_envelope, wait_ack=wait_ack)
        return resolved, info, handle

    def refresh_submitted(self, info: dict[str, Any], handle: Any) -> dict[str, Any]:
        """Update a ``submit_action(wait_ack=False)`` info after the acks were pumped."""
        return self.refresh_action_info(info, handle)

    def pump_actions(self) -> None:
        """Drain available acknowledgements without blocking."""
        try:
            self.action_client.pump()
        except ActionClientError as exc:  # pragma: no cover - defensive
            LOG.debug("instance %s: pump failed: %s", self.instance_id, exc)

    def complete_step(
        self,
        resolved: ResolvedAction,
        action_info: dict[str, Any],
        envelope: StateEnvelope | None,
        *,
        fresh: bool = True,
    ):
        """Score the action submitted by :meth:`submit_action` into ``envelope``."""
        return self._complete_step(resolved, action_info, self._last_envelope, envelope, fresh)

    @staticmethod
    def _is_newer(previous: StateEnvelope | None, candidate: StateEnvelope) -> bool:
        """Strictly-newer test used to reject a re-read of the same frame.

        A different reader ``generation`` means the source truncated or was replaced (a
        cleared state file, or the game process restarted): the candidate belongs to a new
        stream, so it is newer even if its ``frame_id`` restarted at zero.  Otherwise
        ``frame_id`` is authoritative when both frames have one; ``timestamp`` breaks a
        tie when it does not.  Falling back to object identity keeps the contract honest:
        a frame that cannot be shown to be newer is not treated as new.
        """
        if previous is None:
            return True
        if candidate.generation != previous.generation:
            return True
        prev_frame = previous.canonical.frame_id
        cur_frame = candidate.canonical.frame_id
        if prev_frame is not None and cur_frame is not None:
            return cur_frame > prev_frame
        prev_ts = previous.canonical.timestamp
        cur_ts = candidate.canonical.timestamp
        if prev_ts is not None and cur_ts is not None:
            return cur_ts > prev_ts
        return candidate is not previous

    def _build_observation(self, envelope: StateEnvelope | None) -> dict[str, np.ndarray]:
        if envelope is None:
            # No frame yet: an explicit all-padding observation rather than a fabricated
            # state.
            return self.observation_spec.empty_observation()

        observation, stats = self.builder.build(envelope)
        self._last_build_stats = stats
        if any(stats.overflow.values()) and not self._truncation_warned:
            self._truncation_warned = True
            self._rate_limited.warning(
                f"entity_overflow.{self.instance_id}",
                "instance %s: entity lists exceeded observation caps %s; extras were "
                "dropped deterministically (nearest first)",
                self.instance_id,
                {k: v for k, v in stats.overflow.items() if v},
            )
        return observation

    def _build_info(
        self,
        envelope: StateEnvelope | None,
        *,
        fresh: bool,
        reward,
        signals: EpisodeSignals,
        action_info: Mapping[str, Any],
        extra: Mapping[str, Any],
    ) -> dict[str, Any]:
        cfg = self.config
        state = envelope.canonical if envelope is not None else None
        info: dict[str, Any] = {
            "mode": cfg.mode.value,
            "instance_id": cfg.instance_id,
            "episode_step": self._episode_step,
            "observation_is_new": bool(fresh),
            "frame_id": state.frame_id if state is not None else None,
            "timestamp": state.timestamp if state is not None else None,
            "dt": state.dt if state is not None else None,
            "data_age_s": self.state_source.age_s(),
            "stale": (not fresh) or self.state_source.health() is ReaderHealth.STALE,
            "reader_health": self.state_source.health().value,
            "reader": self.state_source.diagnostics(),
            "action": dict(action_info),
            "action_mask": self.action_mask(),
            "episode": signals.as_dict(),
            "reward": None if reward is None else reward.as_dict(),
            "terminated": signals.terminated,
            "truncated": signals.truncated,
            "worker": {
                "instance_id": cfg.instance_id,
                "error": self._worker_error,
                "closed": self._closed,
            },
        }
        if hasattr(self, "_last_build_stats") and envelope is not None:
            info["observation_stats"] = self._last_build_stats.as_dict()
        if cfg.observation.emit_canonical_state and state is not None:
            info["state"] = state.as_dict()
        if cfg.observation.emit_raw_record and envelope is not None and envelope.raw is not None:
            info["raw"] = dict(envelope.raw)
        if envelope is not None and envelope.signals:
            info["signals"] = dict(envelope.signals)
        info.update(extra)

        if cfg.options.get("deterministic_info", False):
            # Offline determinism checks (e.g. ``gymnasium.utils.env_checker``) compare
            # the whole ``info`` dict between two identically-seeded runs.  Wall-clock
            # telemetry and the monotonic request-id counter cannot satisfy that, so this
            # documented test-only mode removes exactly those fields and nothing else.
            info.pop("data_age_s", None)
            info.pop("reader", None)
            info["action"] = {
                key: value for key, value in info["action"].items() if key != "request_id"
            }
            info["episode_index"] = 0
        return info

    # -------------------------------------------------------------------- close
    def close(self) -> None:
        """Release the transport and the state source.  Idempotent."""
        if self._closed:
            return
        try:
            self.action_client.close()
        except Exception as exc:  # pragma: no cover - defensive, close must not raise
            LOG.debug("action client close failed: %s", exc)
        try:
            self.state_source.close()
        except Exception as exc:  # pragma: no cover - defensive
            LOG.debug("state source close failed: %s", exc)
        self._closed = True
        LOG.info("environment %s closed", self.instance_id)

    # --------------------------------------------------------------- diagnostics
    def diagnostics(self) -> dict[str, Any]:
        """A structured snapshot, safe to call at any time."""
        return {
            "instance_id": self.instance_id,
            "mode": self.config.mode.value,
            "closed": self._closed,
            "episode_index": self._episode_index,
            "episode_step": self._episode_step,
            "observation_shapes": {
                key: list(sub.shape) for key, sub in self.observation_space.spaces.items()
            },
            "n_actions": ACTION_DIM,
            "state_source": self.state_source.diagnostics(),
            "action_client": self.action_client.diagnostics(),
            "worker_error": self._worker_error,
        }

    def __enter__(self) -> "HollowKnightEnv":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


