"""Stage 4 of the state pipeline: state sources.

A *state source* is the environment view of "where frames come from".  Three
implementations exist and are deliberately kept apart:

* :class:`JsonlFileStateSource` -- live tailing of the mod file.
* :class:`ReplayStateSource`     -- deterministic replay of a recorded/synthetic file.
* :class:`MockStateSource`       -- seeded synthetic transitions for offline testing.

All three expose the same interface, so the environment never branches on mode for
state handling.  Mode is recorded in diagnostics and in every ``info`` dict.
"""

from __future__ import annotations

import abc
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..config import ReaderConfig
from .reader import JsonlStateReader, LatestRead, LatestStatus
from .schema import (
    BOSS_VALIDITY,
    FRAME_VALIDITY,
    PLAYER_VALIDITY,
    TERRAIN_VALIDITY,
    THREAT_VALIDITY,
    BossState,
    CanonicalState,
    Issue,
    PlayerState,
    ReaderHealth,
    Severity,
    StateEnvelope,
    TerrainState,
    ThreatState,
    full_validity,
)

#: Fully-populated validity bitmasks for synthetic frames.  Derived from the schema so
#: a mock entity never encodes a mask wider than the observation space allows.
PLAYER_MASK = full_validity(PLAYER_VALIDITY)
BOSS_MASK = full_validity(BOSS_VALIDITY)
THREAT_MASK = full_validity(THREAT_VALIDITY)
TERRAIN_MASK = full_validity(TERRAIN_VALIDITY)
FRAME_MASK = full_validity(FRAME_VALIDITY)

__all__ = [
    "StateSource",
    "StateSourceError",
    "JsonlFileStateSource",
    "ReplayStateSource",
    "MockStateSource",
    "MockOptions",
]

LOG = logging.getLogger("hk_rl_env.state.sources")


class StateSourceError(RuntimeError):
    """Raised when a source cannot be used at all (e.g. a live endpoint is missing)."""


class StateSource(abc.ABC):
    """Common interface for anything that hands the environment frames."""

    kind: str = "abstract"

    def start(self) -> None:
        """Prepare the source.  Must not block indefinitely."""

    @abc.abstractmethod
    def read(self, timeout_s: float = 0.0, *, want: int = 1, predicate=None) -> list[StateEnvelope]:
        """Return up to ``want`` new frames (possibly fewer on timeout)."""

    def read_latest(self) -> LatestRead:
        """The newest frame available now, discarding any in between.

        The live file source consumes the whole append and returns only the last
        record, so a caller that clocks itself pays to parse once per decision
        rather than once per produced frame.  Offline sources have no wall-clock
        pacing and no backlog worth discarding: this returns one frame per call,
        exactly like ``read(want=1)``, and reports ``no_new_data`` when the stream
        is exhausted.  Only the live file source distinguishes the other rejection
        reasons.
        """
        frames = self.read(want=1)
        if frames:
            return LatestRead(frames[-1], LatestStatus.FRAME)
        return LatestRead(None, LatestStatus.NO_NEW_DATA)

    @abc.abstractmethod
    def latest(self) -> StateEnvelope | None:
        """Most recent frame, or None.  Never a fabricated or refreshed copy."""

    @abc.abstractmethod
    def health(self) -> ReaderHealth: ...

    @abc.abstractmethod
    def age_s(self) -> float: ...

    @abc.abstractmethod
    def diagnostics(self) -> dict[str, Any]: ...

    def close(self) -> None:
        """Release resources.  Idempotent."""

    def note_action(self, buttons: Sequence[str]) -> None:
        """Tell the source which buttons are about to be pressed.

        Only MockStateSource uses this; for file-based sources it is a documented
        no-op, which is exactly why replay cannot be closed-loop.
        """

    def note_signals(self, signals: Mapping[str, Any]) -> None:
        """Feed externally-sourced events (mock mode, or a future mod extension)."""

    def __enter__(self) -> "StateSource":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

class JsonlFileStateSource(StateSource):
    """Live tailing of the mod JSONL output via :class:`JsonlStateReader`."""

    kind = "live_jsonl"

    def __init__(
        self,
        path: str | os.PathLike[str],
        reader_config: ReaderConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.path = Path(path)
        self.reader = JsonlStateReader(path, reader_config, clock=clock, sleep=sleep)
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        LOG.info("live state source started on %s", self.path)

    def read(self, timeout_s: float = 0.0, *, want: int = 1, predicate=None) -> list[StateEnvelope]:
        if timeout_s <= 0:
            frames = self.reader.poll()
            frames = [f for f in frames if predicate is None or predicate(f)]
            return frames[:want] if want else frames
        frames, _timed_out = self.reader.poll_until(want=want, timeout_s=timeout_s, predicate=predicate)
        return frames

    def read_latest(self) -> LatestRead:
        return self.reader.read_latest()

    def latest(self) -> StateEnvelope | None:
        return self.reader.last

    def health(self) -> ReaderHealth:
        return self.reader.health()

    def age_s(self) -> float:
        return self.reader.data_age_s()

    def diagnostics(self) -> dict[str, Any]:
        data = self.reader.diagnostics()
        data.update({"kind": self.kind, "started": self._started})
        return data

    def close(self) -> None:
        self.reader.close()


class ReplayStateSource(StateSource):
    """Deterministic replay of a JSONL file.

    Every record is parsed and validated through the *same* code path as live mode
    (the internal :class:`JsonlStateReader` is drained with an injected fake clock), so
    malformed/duplicate/out-of-order handling in replay matches live behaviour exactly.

    The trajectory is fixed: whatever the environment does, the next frame is the next
    record in the file.  This makes replay an offline parser/observation test harness,
    **not** closed-loop validation.
    """

    kind = "replay"

    def __init__(
        self,
        path: str | os.PathLike[str],
        reader_config: ReaderConfig | None = None,
        *,
        max_records: int = 200_000,
        start_index: int = 0,
    ) -> None:
        cfg = reader_config or ReaderConfig()
        # Replay must read from the beginning and must never report "stale": there is
        # no live producer behind it.
        cfg = ReaderConfig(**{**cfg.__dict__, "start_at_end": False, "stale_after_s": math.inf})
        fake_time = _FakeClock()
        self.path = Path(path)
        self._reader = JsonlStateReader(
            path, cfg, clock=fake_time, sleep=lambda _s: fake_time.advance(1.0)
        )
        self.max_records = max_records
        self.start_index = max(0, start_index)
        self._frames: list[StateEnvelope] = []
        self._cursor = 0
        self._truncated = False
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        if not self.path.exists():
            raise StateSourceError(f"replay file not found: {self.path}")
        self._frames = self._drain()
        self._cursor = min(self.start_index, len(self._frames))
        LOG.info("replay source loaded %d frame(s) from %s", len(self._frames), self.path)

    def _drain(self) -> list[StateEnvelope]:
        frames: list[StateEnvelope] = []
        while len(frames) < self.max_records:
            batch = self._reader.poll()
            if not batch:
                break
            frames.extend(batch)
        if len(frames) > self.max_records:
            frames = frames[: self.max_records]
        if len(frames) >= self.max_records:
            self._truncated = True
        return frames

    def read(self, timeout_s: float = 0.0, *, want: int = 1, predicate=None) -> list[StateEnvelope]:
        if not self._started:
            self.start()
        out: list[StateEnvelope] = []
        while self._cursor < len(self._frames) and len(out) < max(1, want):
            frame = self._frames[self._cursor]
            self._cursor += 1
            if predicate is None or predicate(frame):
                out.append(frame)
        return out

    def step_cursor(self, count: int = 1) -> None:
        """Advance without emitting (used when the environment skips frames)."""
        self._cursor = min(len(self._frames), self._cursor + max(0, count))

    def seek(self, index: int) -> None:
        self._cursor = max(0, min(len(self._frames), index))

    @property
    def exhausted(self) -> bool:
        return self._cursor >= len(self._frames)

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def total(self) -> int:
        return len(self._frames)

    def latest(self) -> StateEnvelope | None:
        if not self._frames:
            return None
        index = min(self._cursor - 1, len(self._frames) - 1)
        return self._frames[index] if index >= 0 else None

    def health(self) -> ReaderHealth:
        if self.exhausted:
            return ReaderHealth.STALE
        return ReaderHealth.OK

    def age_s(self) -> float:
        # Replay has no wall clock: every frame is as fresh as the cursor says.
        return 0.0

    def diagnostics(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "path": str(self.path),
            "cursor": self._cursor,
            "total": self.total,
            "exhausted": self.exhausted,
            "truncated_at_load": self._truncated,
            "health": self.health().value,
            "reader_stats": self._reader.stats.as_dict(),
            "note": "replay trajectory is fixed; actions do not affect it",
        }

    def close(self) -> None:
        self._reader.close()


class _FakeClock:
    """Monotonic fake clock so replay never sleeps or reads the wall clock."""

    __slots__ = ("now",)

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += max(0.0, delta)


# --------------------------------------------------------------------------- mock


def _fsm_for_step(cycle: Sequence[str | None], step: int) -> str | None:
    """The boss FSM token a synthetic frame carries: ``cycle[step % len(cycle)]``.

    An empty cycle is read as "no FSM at all" rather than dividing by zero.
    """
    values = tuple(cycle) if cycle else (None,)
    return values[step % len(values)]


@dataclass
class MockOptions:
    """Synthetic-generation knobs (all deterministic given ``seed``)."""

    episode_length: int = 64
    boss_count: int = 1
    threat_count: int = 2
    telegraph_count: int = 1
    terrain_count: int = 3
    dt: float = 0.05
    #: Arena rectangle in world units; the player and bosses move inside it.
    arena_x: float = 0.0
    arena_y: float = 0.0
    arena_w: float = 60.0
    arena_h: float = 30.0
    player_h: float = 1.3
    player_w: float = 0.5
    boss_w: float = 0.9
    boss_h: float = 2.6
    boss_hp_start: int = 600
    #: Boss HP removed per attack action (0 disables damage).
    damage_per_attack: int = 20
    #: Boss HP removed per spell action (0 => spells never damage the boss, which lets a
    #: test force a whiffed spell while still spending soul).
    damage_per_spell: int = 0
    #: Soul (``mp``) consumed by one spell action.
    mp_cost_per_spell: int = 33
    #: Player health (masks) at the start of an episode.
    player_hp_start: int = 9
    #: Soul (``mp``) at the start of an episode.
    mp_start: int = 99
    #: How many consecutive frames ``is_attacking`` stays True after one attack action.
    #: Values > 1 exercise the "a run of True frames is one attack" rule.
    attack_frames: int = 2
    #: Nail art emitted while attacking (``"none"`` for a plain nail swing).
    nail_art_type: str = "none"
    #: The boss FSM token emitted each step, cycled by ``step % len(fsm_cycle)``.  ``None``
    #: emits a frame with *no* FSM, which is what the default cycle exercises: the model
    #: refuses a present boss whose FSM one-hot lights no slot, and the observation builder
    #: counts the token as out-of-vocabulary.  A training run sets a cycle containing no
    #: ``None`` (e.g. ``("Idle",)``) so every synthetic frame is a valid model input.
    fsm_cycle: tuple[str | None, ...] = ("Laser", "Idle", "Evade Antic", None)
    #: Step at which the player takes a fixed amount of damage (None disables it).
    player_damage_step: int | None = None
    #: Masks lost when ``player_damage_step`` fires.
    player_damage_amount: int = 1
    #: Step index at which the boss is defeated (None disables the event).
    boss_defeat_step: int | None = 40
    #: Step index at which the player dies (None disables the event).
    player_death_step: int | None = None
    #: If set, the source stops producing frames after this many steps.
    stall_after_step: int | None = None
    #: If set, the source emits a scenario signal under ``signal_name`` on that step.
    signal_step: int | None = None
    signal_name: str = "external_signal"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "MockOptions":
        if not data:
            return cls()
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise StateSourceError(f"unknown mock option(s): {sorted(unknown)}")
        return cls(**dict(data))


class MockStateSource(StateSource):
    """Deterministic, seeded synthetic state with configurable structure and events.

    The generator never reads the game.  It exists so the environment lifecycle,
    action mapping, reward decomposition, timeout handling and multi-worker isolation
    can be tested end to end and reproducibly.
    """

    kind = "mock"

    def __init__(
        self,
        options: MockOptions | Mapping[str, Any] | None = None,
        *,
        seed: int | None = None,
        instance_id: str = "mock",
    ) -> None:
        self.options = options if isinstance(options, MockOptions) else MockOptions.from_mapping(options)
        self.seed = 0 if seed is None else int(seed)
        self.instance_id = instance_id
        self._rng = _Lcg(self.seed)
        self._step = 0
        self._frame_id = 1000 + (abs(self.seed) % 1000)
        self._time = 0.0
        self._boss_hp = self.options.boss_hp_start
        self._player_hp = self.options.player_hp_start
        self._player_mp = self.options.mp_start
        self._attack_ttl = 0
        self._pending_action: tuple[str, ...] | None = None
        self._signals: dict[str, Any] = {}
        self._latest: StateEnvelope | None = None
        self._last_read_time = time.monotonic()
        self._started = False

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        # No frame is generated here: generation must happen only when the caller asks
        # for one, otherwise ``start()`` would silently consume a step of the seeded
        # sequence and break reproducibility between the first and later resets.
        self._started = True
        LOG.debug("mock source %s started (seed=%d)", self.instance_id, self.seed)

    def reset(self, *, seed: int | None = None) -> None:
        """Rebuild the generator state.  Called by ``env.reset()``."""
        if seed is not None:
            self.seed = int(seed)
        self._rng = _Lcg(self.seed)
        self._step = 0
        self._frame_id = 1000 + (abs(self.seed) % 1000)
        self._time = 0.0
        self._boss_hp = self.options.boss_hp_start
        self._player_hp = self.options.player_hp_start
        self._player_mp = self.options.mp_start
        self._attack_ttl = 0
        self._pending_action = None
        self._signals = {}
        self._latest = None
        self._last_read_time = time.monotonic()

    # -------------------------------------------------------------- interface
    def note_action(self, buttons: Sequence[str]) -> None:
        self._pending_action = tuple(buttons)

    def note_signals(self, signals: Mapping[str, Any]) -> None:
        self._signals.update(signals)

    def read(self, timeout_s: float = 0.0, *, want: int = 1, predicate=None) -> list[StateEnvelope]:
        """Produce the next synthetic frame(s).  Never blocks."""
        out: list[StateEnvelope] = []
        for _ in range(max(1, want)):
            if self._stalled:
                break
            frame = self._generate()
            if predicate is None or predicate(frame):
                out.append(frame)
        return out

    @property
    def _stalled(self) -> bool:
        limit = self.options.stall_after_step
        return limit is not None and self._step >= limit

    def latest(self) -> StateEnvelope | None:
        return self._latest

    def health(self) -> ReaderHealth:
        if not self._started:
            return ReaderHealth.NO_DATA
        if self._stalled:
            return ReaderHealth.STALE
        return ReaderHealth.OK

    def age_s(self) -> float:
        # A mock frame is produced on demand, so there is no producer latency to
        # measure: the age is exactly zero, deterministically.  Reporting wall-clock
        # time here would leak non-determinism into the observation.
        return 0.0

    def diagnostics(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "instance_id": self.instance_id,
            "seed": self.seed,
            "synthetic_step": self._step,
            "boss_hp": self._boss_hp,
            "stalled": self._stalled,
            "health": self.health().value,
        }

    def close(self) -> None:
        self._started = False


    # -------------------------------------------------------------- generation
    def _generate(self) -> StateEnvelope:
        o = self.options
        self._step += 1
        self._frame_id += 1
        self._time += o.dt

        # Actions: an attack starts a run of ``is_attacking`` frames and removes boss HP
        # once; a spell spends soul (``mp``) and removes ``damage_per_spell``.  Keeping
        # the boss damage at 0 for a spell lets a test force a whiffed spell that still
        # cost soul.
        buttons = self._pending_action or ()
        if "attack" in buttons:
            self._attack_ttl = max(1, o.attack_frames)
            if o.damage_per_attack:
                self._boss_hp = max(0, self._boss_hp - o.damage_per_attack)
        if "spell" in buttons:
            self._player_mp = max(0, self._player_mp - o.mp_cost_per_spell)
            if o.damage_per_spell:
                self._boss_hp = max(0, self._boss_hp - o.damage_per_spell)
        self._pending_action = None

        is_attacking = self._attack_ttl > 0
        if is_attacking:
            self._attack_ttl -= 1
        nail_art_type = o.nail_art_type if is_attacking else "none"

        # Damage taken: a single, explicit event so the damage-taken reward path is
        # exercised deterministically (the real producer reports ``player.hp`` directly).
        if o.player_damage_step is not None and self._step == o.player_damage_step:
            self._player_hp = max(0, self._player_hp - o.player_damage_amount)
        if o.player_death_step is not None and self._step >= o.player_death_step:
            # The explicit death signal and the state must agree: the mock used to emit
            # player_dead while leaving nine masks on the player, which a producer-latch
            # guard now (correctly) treats as stale.
            self._player_hp = 0

        defeated = o.boss_defeat_step is not None and self._step >= o.boss_defeat_step
        if defeated:
            self._boss_hp = 0

        # Player position: deterministic pseudo-random walk inside the arena.
        px = o.arena_x + (o.arena_w / 2.0) + self._rng.uniform(-1.0, 1.0) * (o.arena_w / 4.0)
        py = o.arena_y + self._rng.uniform(0.0, 1.0) * (o.arena_h / 2.0)
        vx = self._rng.uniform(-1.0, 1.0)
        on_ground = (self._step % 7) < 5

        facing = "right" if vx >= 0 else "left"
        move_state = "airborne" if not on_ground else ("running" if abs(vx) > 0.1 else "idle")

        player = PlayerState(
            x=px, y=py, w=o.player_w, h=o.player_h,
            can_dash=True, can_dark_dash=(self._step % 5 != 0), can_jump=True,
            wall_touching=(self._step % 11 == 0), mp=self._player_mp,
            state=move_state, is_invincible=(self._step % 13 == 0), facing=facing,
            hp=self._player_hp, is_attacking=is_attacking, nail_art_type=nail_art_type,
            charge=0.0,
            validity=PLAYER_MASK,
        )

        bosses: list[BossState] = []
        for index in range(o.boss_count):
            if defeated and index == 0:
                continue
            bx = o.arena_x + (o.arena_w / 2.0) + index * 3.0 + self._rng.uniform(-2.0, 2.0)
            by = o.arena_y + (o.arena_h / 2.0) + self._rng.uniform(-1.0, 1.0)
            fsm = _fsm_for_step(o.fsm_cycle, self._step)
            bosses.append(
                BossState(
                    name=f"mock_boss_{index}",
                    x=bx, y=by, w=o.boss_w, h=o.boss_h,
                    hp=self._boss_hp, fsm=fsm, validity=BOSS_MASK, is_primary=(index == 0),
                )
            )

        primary = bosses[0] if bosses else None

        threats: list[ThreatState] = []
        for index in range(o.threat_count):
            active = (self._step + index) % 3 != 0
            threats.append(
                ThreatState(
                    type=("laser", "spike", "sword")[index % 3],
                    x=px + self._rng.uniform(-6.0, 6.0),
                    y=py + self._rng.uniform(-2.0, 2.0),
                    w=1.5, h=0.4,
                    angle=float((index * 90) % 360),
                    state="active" if active else "warning",
                    validity=THREAT_MASK,
                )
            )
        for _index in range(o.telegraph_count):
            threats.append(
                ThreatState(
                    type="laser", x=px + self._rng.uniform(-8.0, 8.0), y=py, w=4.0, h=0.3,
                    angle=0.0, state="warning", validity=THREAT_MASK,
                )
            )

        terrain: list[TerrainState] = []
        for index in range(o.terrain_count):
            terrain.append(
                TerrainState(
                    type=("colliders", "bounds_cage", "pillar_collider")[index % 3],
                    x=o.arena_x + index * 5.0, y=o.arena_y - 1.0, w=5.0, h=1.0,
                    validity=TERRAIN_MASK,
                )
            )

        signals: dict[str, Any] = {}
        if o.player_death_step is not None and self._step >= o.player_death_step:
            signals["player_dead"] = True
        if defeated:
            signals["boss_defeated"] = True
        if self._step == 1:
            signals["episode_start"] = True
        if o.signal_step is not None and self._step == o.signal_step:
            signals[o.signal_name] = True
        signals.update(self._signals)

        frame = CanonicalState(
            timestamp=self._time,
            frame_id=self._frame_id,
            dt=o.dt,
            player=player,
            boss=primary,
            bosses=tuple(bosses),
            threats=tuple(threats),
            terrain=tuple(terrain),
            validity=FRAME_MASK,
            issues=(Issue("synthetic", "generated by MockStateSource", Severity.INFO),),
            raw_counts={"bosses": len(bosses), "threats": len(threats), "terrain": len(terrain)},
        )
        self._last_read_time = time.monotonic()
        envelope = StateEnvelope(
            canonical=frame,
            raw=None,
            ingest_time=self._last_read_time,
            generation=1,
            signals=signals,
        )
        self._latest = envelope
        return envelope


class _Lcg:
    """Tiny deterministic PRNG so mock runs are reproducible without numpy state.

    ``random.Random`` would also work, but a local generator keeps mock output immune
    to any global seeding a caller might do.
    """

    __slots__ = ("_state",)

    def __init__(self, seed: int) -> None:
        self._state = (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)

    def next_u32(self) -> int:
        self._state = (self._state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return (self._state >> 32) & 0xFFFFFFFF

    def uniform(self, low: float, high: float) -> float:
        return low + (high - low) * (self.next_u32() / 4294967296.0)
