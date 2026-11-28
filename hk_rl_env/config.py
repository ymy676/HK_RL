"""Centralised configuration for the Hollow Knight structured-state RL environment.

Every tunable lives here (or in a YAML file loaded by :func:`load_configs`) rather
than being scattered as literals through the implementation.  All dataclasses are
plain, serialisable and validated on construction.

Design notes
------------
* Defaults that are *derived from an authorised source* carry a comment naming that
  source.  Defaults that are guesses are explicitly labelled ``UNVERIFIED`` and are
  expected to be calibrated against a live capture before training.
* ``length_normalizer`` defaults to ``50.0`` world units, taken from OC_STORM's
  ``distance_normalize_factor`` (``envs/hollow_knight/env_wrapper.py``), which uses
  Hollow Knight Unity world units for the same purpose.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "Mode",
    "ReaderConfig",
    "ObservationConfig",
    "ActionConfig",
    "RewardConfig",
    "EpisodeConfig",
    "ResetConfig",
    "EnvConfig",
    "InstanceConfig",
    "ConfigError",
    "load_configs",
    "load_instances",
    "load_reward_config",
    "boss_directory",
    "available_bosses",
    "load_boss_document",
    "load_boss_instances",
    "BOSS_CONFIG_ROOT",
    "BOSS_CONFIG_NAME",
    "BOSS_VOCABULARY_NAME",
    "BOSS_REWARD_NAME",
    "RESET_FIRST_RUN",
    "RESET_ON_FAILURE",
    "STATE_DIR_ENV",
    "state_directory",
    "state_path",
    "DEFAULT_STATE_PATH",
]

#: Overrides the per-user state directory.  Its main use is a launcher or a test that wants
#: the producer and the Python reader to agree on a directory without hard-coding a user
#: name.  ``HKRL_INSTANCE_CONFIG`` is the per-process selector for the game side.
STATE_DIR_ENV = "HKRL_STATE_DIR"


def state_directory() -> Path:
    """The game's ``Application.persistentDataPath`` for Hollow Knight on this host.

    On Windows that is ``%USERPROFILE%/AppData/LocalLow/Team Cherry/Hollow Knight``.
    ``HKRL_STATE_DIR`` overrides it (used by the multi-instance launcher and tests); the
    result never contains a hard-coded user name.
    """
    override = os.environ.get(STATE_DIR_ENV)
    if override:
        return Path(override).expanduser()
    home = os.environ.get("USERPROFILE") or str(Path.home())
    return Path(home) / "AppData" / "LocalLow" / "Team Cherry" / "Hollow Knight"


def state_path(file_name: str) -> Path:
    """Resolve one state file name under :func:`state_directory`.

    The name is validated by the producer as a bare file name; this helper also refuses a
    path so a Python configuration cannot silently point outside the directory.
    """
    name = Path(file_name)
    if name.name != str(name) or name.is_absolute():
        raise ConfigError(f"state file name must be a bare file name, got {file_name!r}")
    return state_directory() / name.name


#: Default state file written by the HKRLEnvV2 mod for a single, unconfigured instance.
DEFAULT_STATE_PATH = str(state_path("rl_state.jsonl"))

#: Root of the per-boss configuration folders (``configs/bosses/<boss>/``).  One folder per
#: boss keeps that boss's scene, vocabularies, model architecture and hyper-parameters in one
#: place; see ``docs/boss_configs.md``.
BOSS_CONFIG_ROOT = Path("configs/bosses")

#: The hand-written configuration inside a boss folder.  Tooling never writes this file.
BOSS_CONFIG_NAME = "config.yaml"

#: The generated vocabulary file inside a boss folder, written by
#: ``scripts/extract_vocabularies.py --write``.
BOSS_VOCABULARY_NAME = "vocabulary.yaml"

#: The hand-written reward weights inside a boss folder.  Flat :class:`RewardConfig` fields,
#: the same format :func:`load_reward_config` accepts (a single ``reward:`` wrapper is also
#: accepted).  A boss folder may split its reward weights out of ``config.yaml`` so that file
#: stays about the fight and this one about the numbers; the loader merges the two into
#: ``shared.reward`` and rejects a weight set in both.
BOSS_REWARD_NAME = "reward.yaml"


class ConfigError(ValueError):
    """Raised when a configuration is internally inconsistent or duplicated."""


class Mode(str, Enum):
    """Environment mode.  Modes are never switched implicitly."""

    LIVE = "live"
    REPLAY = "replay"
    MOCK = "mock"


class OutOfOrderPolicy(str, Enum):
    """Documented policy for records whose ``frame_id`` is below the last accepted one."""

    #: Drop the record entirely (default).  Counts as an out-of-order frame.
    REJECT = "reject"
    #: Accept the record and treat it as the new current state.
    ACCEPT = "accept"
    #: Accept only if its ``timestamp`` is newer than the last accepted timestamp.
    ACCEPT_IF_NEWER_TIMESTAMP = "accept_if_newer_timestamp"


class OnStateTimeout(str, Enum):
    """What ``step()`` does when no fresh observation arrives inside the budget."""

    #: End the episode with ``truncated=True`` (safe default for training loops).
    TRUNCATE = "truncate"
    #: Return the last known observation with ``info['observation_is_new'] = False``.
    FLAG = "flag"
    #: Raise :class:`hk_rl_env.envs.hk_env.StateTimeoutError`.
    RAISE = "raise"


@dataclass(frozen=True)
class ReaderConfig:
    """Incremental JSONL reader behaviour."""

    poll_interval_s: float = 0.005
    #: A frame whose local ingest time is older than this is reported as stale.
    stale_after_s: float = 0.5
    #: Hard cap on a single line; a longer partial line is discarded as malformed so a
    #: corrupt writer cannot grow the reader's buffer without bound.
    max_line_bytes: int = 1_000_000
    #: Hard cap on how many *accepted* records one poll may return.
    max_accepted_per_poll: int = 1_000
    #: Hard cap on retained bytes for the incomplete trailing line.
    max_partial_buffer_bytes: int = 1_000_000
    out_of_order_policy: OutOfOrderPolicy = OutOfOrderPolicy.REJECT
    #: When False (default) a repeated ``frame_id`` is dropped, never treated as a
    #: new transition.
    accept_duplicate_frames: bool = False
    #: Skip everything already present when the reader first opens the file.  Intended
    #: for live tailing; replay mode always starts at the beginning.
    start_at_end: bool = False
    encoding: str = "utf-8"
    #: Additional cap on how many bytes one poll may ingest.
    max_total_bytes_per_poll: int = 8_000_000

    def validate(self) -> None:
        if self.poll_interval_s <= 0:
            raise ConfigError("reader.poll_interval_s must be > 0")
        if self.stale_after_s < 0:
            raise ConfigError("reader.stale_after_s must be >= 0")
        if self.max_line_bytes < 16:
            raise ConfigError("reader.max_line_bytes must be >= 16")
        if self.max_accepted_per_poll < 1:
            raise ConfigError("reader.max_accepted_per_poll must be >= 1")


@dataclass(frozen=True)
class ObservationConfig:
    """Fixed-shape observation contract.

    Changing any field here changes the public observation shape and therefore the
    environment's ``observation_space``.  Shapes are stable for a given config even
    when entity counts vary within a frame.
    """

    max_bosses: int = 4
    max_threats: int = 16
    max_telegraphs: int = 16
    max_terrain: int = 24

    #: World units used to scale every length/offset before clipping.  See module
    #: docstring: 50.0 follows OC_STORM's distance normalisation for the same units.
    length_normalizer: float = 50.0
    #: Absolute clip applied after scaling (keeps the Box space bounded).
    position_clip: float = 4.0
    #: ``PlayerData.MPCharge`` full value (Hollow Knight: 99).
    mp_normalizer: float = 99.0

    #: Player HP and boss HP are **not** observation features.  Both used to be scaled
    #: into the observation (``player.hp / hp_normalizer``, ``bosses[].hp /
    #: boss_hp_normalizer``) and both were removed on 2026-10-25 at the user's request:
    #: the model sees health only through the reward, never as an input column.

    #: Entity caps are a modelling choice; selection is deterministic (nearest first).
    entity_selection: str = "nearest_to_player"

    #: Closed one-hot vocabularies for categorical fields.  Each is meant to be the
    #: complete set of tokens the field can take; a value outside the list lights no
    #: slot and is counted as a diagnostic.  These are the sets to enumerate before
    #: training.
    threat_type_vocab: tuple[str, ...] = (
        # Grounded in ThreatSystem.DeriveType (authorised source): these are the
        # tokens the mod itself can emit for a threat's ``type``.
        "laser",
        "spike",
        "sword",
        "orb",
        "nail",
        "wall",
        "totem",
        "projectile",
    )
    terrain_type_vocab: tuple[str, ...] = (
        # Grounded in the mod README / task-supplied record: sanitised terrain names.
        "colliders",
        "pillar_collider",
        "invis_wall_collider",
        "bounds_cage",
    )
    boss_fsm_vocab: tuple[str, ...] = (
        # The producer emits a PlayMaker ``ActiveStateName``.  The full closed set is
        # scene-specific (Absolute Radiance's states are scene data, not code), so it
        # must be enumerated per boss before training; the sentinel below is a
        # placeholder, not the real set.
        "none",
    )
    nail_art_vocab: tuple[str, ...] = (
        # Verified against the live producer: ``none`` plus the three nail arts with their
        # sanitised names (``player.nail_art_type``).
        "none",
        "great_slash",
        "cyclone_slash",
        "dash_slash",
    )

    #: Keep the raw parsed record in ``info`` for diagnostics/debugging.
    emit_raw_record: bool = True
    #: Keep the canonicalised (but unnormalised) state in ``info``.
    emit_canonical_state: bool = True

    def validate(self) -> None:
        for name in ("max_bosses", "max_threats", "max_telegraphs", "max_terrain"):
            if getattr(self, name) < 1:
                raise ConfigError(f"observation.{name} must be >= 1")
        if self.length_normalizer <= 0:
            raise ConfigError("observation.length_normalizer must be > 0")
        if self.position_clip <= 0:
            raise ConfigError("observation.position_clip must be > 0")
        if self.mp_normalizer <= 0:
            raise ConfigError("observation.mp_normalizer must be > 0")
        for name in ("threat_type_vocab", "terrain_type_vocab", "boss_fsm_vocab", "nail_art_vocab"):
            vocab = getattr(self, name)
            if not vocab:
                raise ConfigError(f"observation.{name} must not be empty")
            if len(set(vocab)) != len(vocab):
                raise ConfigError(f"observation.{name} must not contain duplicates")
        if self.entity_selection != "nearest_to_player":
            raise ConfigError(
                f"observation.entity_selection {self.entity_selection!r} is not implemented"
            )


@dataclass(frozen=True)
class ActionConfig:
    """MultiBinary action space and its semantics.

    The action space is :class:`gymnasium.spaces.MultiBinary` over the tokens in
    :data:`hk_rl_env.action.spec.ACTION_BUTTONS` -- the eight button keys plus the ``noop``
    mask, so one action is a length-9 vector of ``0``/``1``.  Each command *sets the held
    button state*: a set bit means "hold this button", a clear bit means "release it".  The
    noop slot is a mask, not a button: when it is set nothing is held at all.  The action
    *definitions* (what each button means, how a token becomes a game-side input) live in
    :mod:`hk_rl_env.action.spec`, separated from the transport that carries them.
    """

    #: Small penalty charged when an action includes an attack/spell button and the
    #: action differs from the previous one (OC_STORM applies the same idea; see
    #: ``env_wrapper.py: send_action``).
    attack_action_penalty: float = 0.0
    #: Timeout for waiting for the game side to acknowledge a transmitted command.
    ack_timeout_s: float = 0.5
    #: Number of transport retries after the first attempt (0 disables retries).
    max_retries: int = 1
    #: Base backoff between retries, in seconds.
    retry_backoff_s: float = 0.05
    #: Optional per-instance game-side input names for the button tokens used by
    #: ``hk_rl_env.action.spec``.  Empty means "use the documented default mapping".
    button_bindings: Mapping[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        if self.ack_timeout_s <= 0:
            raise ConfigError("action.ack_timeout_s must be > 0")
        if self.max_retries < 0:
            raise ConfigError("action.max_retries must be >= 0")
        if self.retry_backoff_s < 0:
            raise ConfigError("action.retry_backoff_s must be >= 0")


@dataclass(frozen=True)
class RewardConfig:
    """Reward component weights.  Every component is reported in ``info['reward'][...]``.

    Each component is computed independently and weighted independently, and is reported
    both *raw* and *weighted* (see :class:`hk_rl_env.envs.reward.RewardBreakdown`), so the
    total is always decomposable and no shaping term can hide behind another.

    All weights live in this one dataclass (and in a YAML file loaded by
    :func:`load_reward_config`, or a boss folder's ``reward.yaml`` merged into
    ``shared.reward``), so they can be retuned without touching code.  Penalties default to
    ``0.0``: a term is *implemented and available* whether or not it is on, and
    ``configs/reward.yaml`` supplies a recommended non-zero set.

    Availability of the inputs, verified against the producer schema:

    * boss HP (``bosses[].hp``) -> ``damage_dealt``, ``boss_defeat``;
    * player HP (``player.hp``) -> ``damage_taken``;
    * player/boss boxes -> ``distance_shaping``, ``distance_band``;
    * ``player.is_attacking`` / ``player.nail_art_type`` and ``bosses[].hp`` -> the
      ``whiffed_attack`` term (an attack run that lands no damage);
    * ``player.mp`` (soul) and ``bosses[].hp`` -> the ``whiffed_spell`` term (a spell cast
      that lands no damage).
    """

    #: Reward per point of boss HP removed, sum over bosses.
    damage_dealt_weight: float = 1.0
    #: HP-delta normaliser applied before weighting (OC_STORM uses 32 for a base
    #: nail hit; see ``env_wrapper.py: attack_normalize_factor``).
    damage_dealt_normalizer: float = 32.0
    #: Penalty magnitude per mask of player HP lost, applied as a negative reward
    #: (``-abs(damage_taken_penalty) * hp_lost / damage_taken_normalizer``).  0 when either
    #: frame reports no ``player.hp``.
    damage_taken_penalty: float = 0.0
    damage_taken_normalizer: float = 1.0
    #: Bonus when a boss that had been present is gone with last-seen hp <= 0.
    boss_defeat_weight: float = 0.0
    #: Also count the removal of one boss from a non-empty group as a defeat, even when
    #: its last reported HP was above zero.  Some producers destroy a defeated entity
    #: before the final HP delta is sampled (the Godhome Mantis Lords' clones leave
    #: ``bosses[]`` at a fixed HP floor).  Off by default: a scene change also removes
    #: bosses, so this is only for fights whose arena does not change when a member dies.
    #: A total wipe -- death, scene change or the final kill -- is never paid by this
    #: rule; the explicit ``boss_defeated`` signal pays the win.
    boss_defeat_on_removal: bool = False
    #: Potential-based approach shaping (difference of player<->boss distance),
    #: following OC_STORM's ``distance_reward_scale``/``distance_normalize_factor``.
    #: It rewards *approaching*, not being close: a constant distance earns nothing.
    distance_shaping_weight: float = 0.1
    distance_shaping_normalizer: float = 50.0
    #: Potential-based "keep a sensible distance" shaping: a dead-zone band of half-width
    #: ``distance_band_tolerance`` around ``preferred_distance``.  Because the potential is
    #: flat inside the band, merely sitting close to the boss earns nothing (this is what
    #: keeps the reward from unconditionally pulling the agent onto the boss); moving
    #: *toward* the band from either side is rewarded.  Off by default.
    distance_band_weight: float = 0.0
    preferred_distance: float = 10.0
    distance_band_tolerance: float = 5.0
    #: Small negative survival term applied **once per environment step** (per ``step()``
    #: call), independent of ``dt``: it does not scale with wall-clock or frame time, so a
    #: policy cannot game it by varying action duration.  Intended to be small: it must not
    #: dominate the objective nor reward stalling by itself.
    step_penalty: float = 0.0
    #: Bonus for a step whose action holds **nothing**: the explicit ``noop`` slot, or a
    #: vector with no button set (behaviourally identical -- an empty held set).  Constant
    #: per such step, so it also pays for standing still indefinitely: keep it small
    #: relative to ``damage_dealt_weight`` and tune it against ``step_penalty``.
    noop_reward_weight: float = 0.0
    #: Penalty per whiffed attack: an attack run (a run of ``player.is_attacking`` frames,
    #: or of a non-``none`` ``nail_art_type``) that lands no boss damage within
    #: ``whiff_window_steps`` steps.
    whiffed_attack_penalty: float = 0.0
    #: Penalty per whiffed spell: a spell cast (detected as a drop in ``player.mp``, i.e.
    #: soul spent) that lands no boss damage within ``whiff_window_steps`` steps.
    whiffed_spell_penalty: float = 0.0
    #: How many steps after an attack/spell may still land a hit before it counts as a
    #: whiff.
    whiff_window_steps: int = 2
    #: Charge applied when the state source produced no fresh observation.
    state_timeout_penalty: float = 0.0
    #: Charge applied when the transport reported a command timeout/error.
    action_failure_penalty: float = 0.0

    def validate(self) -> None:
        if not isinstance(self.boss_defeat_on_removal, bool):
            raise ConfigError(
                "reward.boss_defeat_on_removal must be a bool (got "
                f"{type(self.boss_defeat_on_removal).__name__})"
            )
        if self.damage_dealt_normalizer <= 0:
            raise ConfigError("reward.damage_dealt_normalizer must be > 0")
        if self.damage_taken_normalizer <= 0:
            raise ConfigError("reward.damage_taken_normalizer must be > 0")
        if self.distance_shaping_normalizer <= 0:
            raise ConfigError("reward.distance_shaping_normalizer must be > 0")
        if self.distance_band_tolerance <= 0:
            raise ConfigError("reward.distance_band_tolerance must be > 0")
        if self.whiff_window_steps < 0:
            raise ConfigError("reward.whiff_window_steps must be >= 0")


@dataclass(frozen=True)
class EpisodeConfig:
    """Episode limits and termination policy."""

    max_episode_steps: int = 1000
    #: Wall-clock budget for the whole episode; 0 disables the check.
    max_episode_seconds: float = 0.0
    #: Observation budget for one ``step()``; exceeded -> :class:`OnStateTimeout`.
    step_timeout_s: float = 2.0
    on_state_timeout: OnStateTimeout = OnStateTimeout.TRUNCATE
    #: Minimum number of *new* frames a step must see before it returns.
    min_new_frames_per_step: int = 0
    #: Decisions per second of **game time**.  The environment keeps reading frames until
    #: this much game time has passed since the previous decision, then acts on the newest
    #: one it has seen.  ``0`` -- the default -- decides on every new frame, which is what
    #: every existing config does.
    #:
    #: The producer samples at 40 Hz (``StateObserver.SamplePeriod = 0.025f``, frame
    #: quantised -- about 35 samples a second at a 250 fps fight), so
    #: ``decisions_per_second = 9`` spends three or four frames per decision and averages
    #: exactly nine per game second (the schedule accumulates, so the rounding does not
    #: drift the rate down).  The action is level-based, so the held buttons keep applying
    #: across the skipped frames: the game runs at full rate, only the policy is slower.
    #:
    #: Live sources only.  Mock and replay hand over one frame per read and always step on
    #: every frame; a producer that writes no ``timestamp`` cannot be paced and is stepped
    #: per frame too.
    decisions_per_second: float = 0.0
    #: How much *game* time one second of the producer's clock covers.  The producer samples
    #: on game time but stamps each frame with ``Time.realtimeSinceStartup``, the unscaled
    #: real clock, so a game running with ``Time.timeScale = 3`` (the receiver's
    #: ``time_scale``) plays three seconds of fight per second of that clock.
    #: ``decisions_per_second`` is a rate per
    #: game second, so the schedule divides it by this factor: at ``game_speed = 3`` and
    #: ``decisions_per_second = 9`` the environment decides every 1/27 s of producer time,
    #: which is every 1/9 s of fight -- the same cadence, three times as often in wall time.
    #:
    #: It must equal the instance's ``time_scale`` in the mod configuration.  The launcher
    #: writes both from one ``--time-scale`` value, so an instance cannot be sped up without
    #: its pacing following.  ``1`` -- the default -- is an unsped game.
    game_speed: float = 1.0
    #: Terminate when the primary boss disappears with last-seen hp <= 0.  Off by
    #: default: the mod drops a boss from ``bosses[]`` on scene change too, so a
    #: disappearance alone is not proof of defeat.
    terminate_on_boss_defeat: bool = False
    #: Terminate when a configured external signal fires (mock mode / future mod fields).
    terminate_on_external_signal: bool = True
    #: Terminate as soon as the player's HP falls relative to the previous step.  This
    #: makes "take one hit" the episode boundary (and therefore the fight restart) without
    #: waiting for death.  A death is still reported as ``player_dead`` first when the
    #: record carries that signal; otherwise a fall to zero is reported as damage.
    terminate_on_player_damage: bool = False

    def validate(self) -> None:
        if self.max_episode_steps < 1:
            raise ConfigError("episode.max_episode_steps must be >= 1")
        if self.step_timeout_s <= 0:
            raise ConfigError("episode.step_timeout_s must be > 0")
        if self.min_new_frames_per_step < 0:
            raise ConfigError("episode.min_new_frames_per_step must be >= 0")
        if self.decisions_per_second < 0:
            raise ConfigError("episode.decisions_per_second must be >= 0")
        if self.game_speed <= 0:
            raise ConfigError("episode.game_speed must be > 0")


#: Accepted values of :attr:`ResetConfig.first_reset`.  ``attach`` means the first
#: ``reset()`` of a run only releases the keys and adopts the game's current state; the
#: reference project does the same through its ``first_run`` flag.  Every later reset
#: restarts the fight.
RESET_FIRST_RUN: tuple[str, ...] = ("attach", "restart")

#: Accepted values of :attr:`ResetConfig.on_failure`.
RESET_ON_FAILURE: tuple[str, ...] = ("raise", "warn")


@dataclass(frozen=True)
class ResetConfig:
    """What ``reset()`` does to the game, beyond releasing the held keys.

    Off by default, deliberately.  Mock and replay have no game to restart, and a live run
    that only wants to *observe* should not start fights; a live instance opts in by naming
    the arena it wants.  Modes are never switched implicitly here either.

    When enabled, ``reset()`` sends one ``reset`` command down the action channel: release
    every held button and load ``boss_scene`` from wherever the knight is -- reloading the
    arena in place when the knight is already standing in it.  A fight in progress is
    ended only when the game is already returning (a death), because that return must
    finish before a new load.  It returns an observation only once the receiver has
    reported that fight live, so the first frame of an episode is the first frame of a
    fight rather than the tail of the previous one.
    """

    #: Restart the fight on ``reset()``.  False leaves ``reset()`` as it was: release the
    #: held keys and attach to whatever the game is already doing.
    enabled: bool = False

    #: Hollow Knight **scene name** of the arena to enter, e.g. ``"GG_Radiance"``.  Required
    #: when ``enabled``.  A scene name rather than a display name, because the game side
    #: resolves it against the statues it finds in ``GG_Workshop``; the receiver writes the
    #: valid names to ``hk_rl_statues.json`` beside its DLL (``scripts/list_bosses.py``
    #: prints them).
    boss_scene: str | None = None

    #: Hall of Gods attunement tier: 0, 1 or 2.  Becomes the fight's ``BossLevel``.
    level: int = 0

    #: How long to wait for the receiver to report the new fight live.  Generous by
    #: default: the sequence includes an arena load and its intro (and, on the return
    #: road, the game's own return to ``GG_Workshop`` before that).
    timeout_s: float = 30.0

    #: The receiver's *own* budget for the sequence, in milliseconds.  Kept below
    #: ``timeout_s`` on purpose so a stuck sequence comes back as a `rejected` ack naming
    #: the phase that hung, rather than as a client-side timeout that says nothing.
    receiver_timeout_ms: int = 20000

    #: What the **first** ``reset()`` of a run does.  ``"attach"`` (the default) mirrors the
    #: reference project's ``first_run`` flag, which skips the game interaction on the first
    #: call and adopts whatever the game is already doing; every later reset restarts.
    #: ``"restart"`` restarts immediately.
    first_reset: str = "attach"

    #: ``"raise"`` (the default) surfaces a failed reset as
    #: :class:`hk_rl_env.envs.hk_env.ResetFailed`; ``"warn"`` logs it and continues with
    #: whatever frames the game does produce.
    on_failure: str = "raise"

    def validate(self) -> None:
        if self.enabled and not self.boss_scene:
            raise ConfigError(
                "reset.enabled requires reset.boss_scene (a Hollow Knight scene name; "
                "see scripts/list_bosses.py)"
            )
        if self.level < 0:
            raise ConfigError("reset.level must be >= 0")
        if self.timeout_s <= 0:
            raise ConfigError("reset.timeout_s must be > 0")
        if self.receiver_timeout_ms <= 0:
            raise ConfigError("reset.receiver_timeout_ms must be > 0")
        if self.first_reset not in RESET_FIRST_RUN:
            raise ConfigError(
                f"reset.first_reset must be one of {RESET_FIRST_RUN}, got {self.first_reset!r}"
            )
        if self.on_failure not in RESET_ON_FAILURE:
            raise ConfigError(
                f"reset.on_failure must be one of {RESET_ON_FAILURE}, got {self.on_failure!r}"
            )


@dataclass(frozen=True)
class EnvConfig:
    """One environment instance's full configuration."""

    instance_id: str = "hollow_knight_0"
    mode: Mode = Mode.MOCK
    #: Path to the mod's JSONL output (live) or to a recorded/synthetic file (replay).
    state_source_path: str | None = None
    #: Instance-specific action endpoint.  Semantics depend on the transport.
    action_endpoint: str | None = None
    #: Transport name: ``mock``, ``socket``, ``null``.  ``socket`` is the real
    #: transport; it requires a game-side receiver that does not exist yet.
    action_transport: str = "mock"
    #: Extra per-mode options (e.g. replay ``start_index``, mock ``episode_length``).
    options: Mapping[str, Any] = field(default_factory=dict)
    seed: int | None = None
    log_level: str = "INFO"

    reader: ReaderConfig = field(default_factory=ReaderConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    reset: ResetConfig = field(default_factory=ResetConfig)

    def validate(self) -> None:
        if not self.instance_id or not isinstance(self.instance_id, str):
            raise ConfigError("instance_id must be a non-empty string")
        try:
            Mode(self.mode)
        except ValueError as exc:  # pragma: no cover - defensive
            raise ConfigError(f"unknown mode {self.mode!r}") from exc
        if self.mode in (Mode.LIVE, Mode.REPLAY) and not self.state_source_path:
            raise ConfigError(f"mode {self.mode.value!r} requires state_source_path")
        if self.mode is Mode.LIVE and self.action_transport != "null" and not self.action_endpoint:
            raise ConfigError("live mode requires action_endpoint (or action_transport='null')")
        self.reader.validate()
        self.observation.validate()
        self.action.validate()
        self.reward.validate()
        self.episode.validate()
        self.reset.validate()

    # ------------------------------------------------------------------ helpers
    def replace(self, **changes: Any) -> "EnvConfig":
        return dataclasses.replace(self, **changes)


@dataclass(frozen=True)
class InstanceConfig:
    """A set of instances plus a shared default, as loaded from YAML."""

    instances: tuple[EnvConfig, ...] = ()
    shared: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate the whole set, including cross-instance isolation invariants."""
        if not self.instances:
            raise ConfigError("no instances configured")
        seen_ids: set[str] = set()
        for cfg in self.instances:
            cfg.validate()
            if cfg.instance_id in seen_ids:
                raise ConfigError(f"duplicate instance_id {cfg.instance_id!r}")
            seen_ids.add(cfg.instance_id)

        # Cross-instance isolation: two live/replay instances must not share a state
        # file, and two instances must not share an action endpoint.  Sharing either
        # would break the per-instance isolation contract this phase is meant to
        # establish.  Mock instances may deliberately share a path (fixtures), so the
        # check is restricted to instances that actually open a file.
        by_path: dict[str, list[str]] = {}
        by_endpoint: dict[str, list[str]] = {}
        for cfg in self.instances:
            if cfg.mode in (Mode.LIVE, Mode.REPLAY) and cfg.state_source_path:
                by_path.setdefault(str(Path(cfg.state_source_path)), []).append(cfg.instance_id)
            if cfg.action_endpoint:
                by_endpoint.setdefault(str(cfg.action_endpoint), []).append(cfg.instance_id)
        for path, ids in by_path.items():
            if len(ids) > 1 and not all(
                c.options.get("allow_shared_state_source", False)
                for c in self.instances
                if c.instance_id in ids
            ):
                raise ConfigError(
                    f"instances {ids} share state_source {path!r}; separate game "
                    "processes do not automatically produce separate state files"
                )
        for endpoint, ids in by_endpoint.items():
            if len(ids) > 1 and not all(
                c.options.get("allow_shared_action_endpoint", False)
                for c in self.instances
                if c.instance_id in ids
            ):
                raise ConfigError(f"instances {ids} share action_endpoint {endpoint!r}")


# --------------------------------------------------------------------------- YAML

#: Nested configuration sections, by field name on :class:`EnvConfig`.
SECTION_TYPES: dict[str, type] = {
    "reader": ReaderConfig,
    "observation": ObservationConfig,
    "action": ActionConfig,
    "reward": RewardConfig,
    "episode": EpisodeConfig,
    "reset": ResetConfig,
}


def _coerce(cfg_cls: type, data: Mapping[str, Any] | None, path: str) -> Any:
    """Build a frozen dataclass from a mapping, rejecting unknown keys.

    Nested sections (``reader``, ``observation``, ``action``, ``reward``, ``episode``)
    are built recursively, so a YAML file can set any field at any depth.
    """
    if data is None:
        return cfg_cls()
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path} must be a mapping, got {type(data).__name__}")
    known = {f.name for f in dataclasses.fields(cfg_cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{path}: unknown key(s) {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        section = SECTION_TYPES.get(key)
        if section is not None:
            kwargs[key] = _coerce(section, value, f"{path}.{key}")
        else:
            kwargs[key] = _coerce_value(cfg_cls, key, value, f"{path}.{key}")
    return cfg_cls(**kwargs)


def _coerce_value(cfg_cls: type, key: str, value: Any, path: str) -> Any:
    """Convert list->tuple and string->enum where the field type requires it."""
    if key == "out_of_order_policy":
        return OutOfOrderPolicy(value)
    if key == "on_state_timeout":
        return OnStateTimeout(value)
    if key == "mode":
        return Mode(value)
    if key.endswith("_vocab") or key.endswith("_names"):
        return tuple(value)
    return value


def load_configs(
    data: Mapping[str, Any],
    shared: Mapping[str, Any] | None = None,
) -> InstanceConfig:
    """Build an :class:`InstanceConfig` from a parsed YAML mapping.

    Accepted shape::

        shared:            # optional; merged into every instance (instance wins)
          action: {...}
          observation: {...}
        instances:
          - instance_id: hollow_knight_0
            mode: mock
            state_source_path: ...
            action_endpoint: ...
    """
    shared = dict(shared or data.get("shared") or {})
    raw_instances = data.get("instances")
    if not raw_instances:
        raise ConfigError("configuration must define a non-empty 'instances' list")

    shared_env = _coerce(EnvConfig, shared, "shared")

    configs: list[EnvConfig] = []
    for idx, raw in enumerate(raw_instances):
        if not isinstance(raw, Mapping):
            raise ConfigError(f"instances[{idx}] must be a mapping")
        configs.append(_merge_env(shared_env, raw, f"instances[{idx}]"))

    cfg = InstanceConfig(instances=tuple(configs), shared=shared)
    cfg.validate()
    return cfg


def _merge_env(shared_env: EnvConfig, raw: Mapping[str, Any], path: str) -> EnvConfig:
    """Merge a shared default with one instance mapping (instance wins per key)."""
    known = {f.name for f in dataclasses.fields(EnvConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"{path}: unknown key(s) {sorted(unknown)}")

    nested_sections = ("reader", "observation", "action", "reward", "episode", "reset")
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key == "mode":
            kwargs[key] = Mode(value)
        elif key in nested_sections:
            base = getattr(shared_env, key)
            merged = {**dataclasses.asdict(base), **(value or {})}
            kwargs[key] = _coerce(type(base), merged, f"{path}.{key}")
        elif key.endswith("_vocab") or key.endswith("_names"):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value

    return dataclasses.replace(shared_env, **kwargs)


def load_instances(path: str | Path) -> InstanceConfig:
    """Load and validate a multi-instance YAML configuration file."""
    import yaml  # local import: PyYAML is only needed for file-based configuration

    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: top level must be a mapping")
    return load_configs(data)


def load_reward_config(path: str | Path) -> RewardConfig:
    """Load a standalone reward-weight YAML file into a :class:`RewardConfig`.

    The file is a flat mapping of :class:`RewardConfig` field names to values, or a mapping
    nested under a single ``reward:`` key.  Unknown keys are rejected, so a typo is a loud
    error rather than a silently-ignored weight.  This is the format a boss folder's
    ``reward.yaml`` uses too (see :data:`BOSS_REWARD_NAME`), except that there the mapping is
    merged into ``shared.reward`` next to the rest of the boss's configuration.
    """
    import yaml  # local import: PyYAML is only needed for file-based configuration

    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return RewardConfig()
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: top level must be a mapping")
    if isinstance(data.get("reward"), Mapping):
        data = data["reward"]
    cfg = _coerce(RewardConfig, data, "reward")
    cfg.validate()
    return cfg


# -------------------------------------------------------------------- boss folders


def _boss_root(root: str | Path | None) -> Path:
    """Resolve a boss-folder root, reading :data:`BOSS_CONFIG_ROOT` at call time.

    Late resolution on purpose: the constant is a module attribute, so a caller (or a test)
    that rebinds it gets the new location rather than whatever was bound at import.
    """
    return Path(BOSS_CONFIG_ROOT if root is None else root)


def boss_directory(name: str, *, root: str | Path | None = None) -> Path:
    """The folder holding one boss's configuration."""
    return _boss_root(root) / str(name)


def available_bosses(*, root: str | Path | None = None) -> tuple[str, ...]:
    """The configured boss names, sorted.  Used to make "no such boss" a diagnosable error."""
    directory = _boss_root(root)
    if not directory.is_dir():
        return ()
    return tuple(sorted(entry.name for entry in directory.iterdir() if entry.is_dir()))


def _read_yaml_mapping(
    path: Path,
    what: str,
    *,
    empty_ok: bool = False,
) -> Mapping[str, Any]:
    """Read one YAML file that must be a mapping (local ``yaml`` import, as elsewhere here).

    ``empty_ok`` treats a file with no content as an empty mapping, which is what an
    untouched ``reward.yaml`` is -- the same rule :func:`load_reward_config` follows.
    """
    import yaml  # local import: PyYAML is only needed for file-based configuration

    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None and empty_ok:
        return {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: {what} must be a mapping")
    return data


def _merge_boss_vocabulary(
    document: Mapping[str, Any],
    vocabulary: Mapping[str, Any],
    config_path: Path,
    vocabulary_path: Path,
) -> dict[str, Any]:
    """Fold a generated vocabulary file's ``observation:`` block into a boss document.

    A key set in *both* files is an error rather than a precedence rule: the vocabulary file
    is generated, so a value repeated in the hand-written file would be exactly the silent
    divergence the rest of this project refuses.
    """
    unknown = sorted(set(vocabulary) - {"observation"})
    if unknown:
        raise ConfigError(
            f"{vocabulary_path}: unknown key(s) {unknown}; a vocabulary file carries a single "
            "top-level 'observation:' mapping"
        )
    generated = vocabulary.get("observation")
    if generated is None:
        return dict(document)
    if not isinstance(generated, Mapping):
        raise ConfigError(f"{vocabulary_path}: 'observation' must be a mapping")

    shared = document.get("shared") or {}
    if not isinstance(shared, Mapping):
        raise ConfigError(f"{config_path}: 'shared' must be a mapping")
    observation = shared.get("observation") or {}
    if not isinstance(observation, Mapping):
        raise ConfigError(f"{config_path}: 'shared.observation' must be a mapping")

    clashes = sorted(set(observation) & set(generated))
    if clashes:
        raise ConfigError(
            f"observation.{clashes[0]} is set in both {config_path} and {vocabulary_path}; "
            f"{vocabulary_path} is generated, so remove it from {config_path} (the generated "
            "file is the one place a vocabulary is written)"
        )

    merged_observation = {**observation, **generated}
    return {
        **document,
        "shared": {**shared, "observation": merged_observation},
    }


def _merge_boss_reward(
    document: Mapping[str, Any],
    reward: Mapping[str, Any],
    config_path: Path,
    reward_path: Path,
) -> Mapping[str, Any]:
    """Merge a boss folder's ``reward.yaml`` into ``shared.reward``.

    Only ``shared.reward`` is touched, and a weight set in **both** files is an error rather
    than a precedence rule: one weight, one place.  The boss file wins over the dataclass
    default simply by being present, which is the point of splitting it out.
    """
    shared = document.get("shared") or {}
    if not isinstance(shared, Mapping):
        raise ConfigError(f"{config_path}: 'shared' must be a mapping")
    inline = shared.get("reward") or {}
    if not isinstance(inline, Mapping):
        raise ConfigError(f"{config_path}: 'shared.reward' must be a mapping")

    clashes = sorted(set(inline) & set(reward))
    if clashes:
        raise ConfigError(
            f"reward.{clashes[0]} is set in both {config_path} and {reward_path}; "
            f"{reward_path} is this boss folder's reward file, so remove it from "
            f"{config_path} (one weight, one place)"
        )

    merged_reward = {**inline, **reward}
    return {
        **document,
        "shared": {**shared, "reward": merged_reward},
    }


def load_boss_document(
    name: str,
    *,
    root: str | Path | None = None,
) -> tuple[Mapping[str, Any], Path]:
    """Read one boss folder's ``config.yaml``, with its sibling files merged in.

    Returns the merged document (the shape :func:`load_configs` accepts) and the path of the
    hand-written file it came from.  The merge is deliberately one-directional and additive:
    ``vocabulary.yaml`` only touches ``shared.observation`` and ``reward.yaml`` only touches
    ``shared.reward``, so a boss folder stays an ordinary instance configuration plus
    vocabularies and an optional reward-weight file.

    A key set in both ``config.yaml`` and its sibling is an error, not a precedence rule (see
    :func:`_merge_boss_vocabulary` and :func:`_merge_boss_reward`).  Both siblings are
    optional: a folder without ``reward.yaml`` simply keeps whatever ``shared.reward`` says
    (the library defaults, where every penalty is 0).
    """
    config_path = boss_directory(name, root=root) / BOSS_CONFIG_NAME
    if not config_path.is_file():
        configured = list(available_bosses(root=root))
        raise ConfigError(
            f"no boss configuration at {config_path}.  --boss takes the producer's boss name "
            "(bosses[].name in the capture, e.g. 'absolute_radiance'), not a scene name -- a "
            "scene name belongs in reset.boss_scene, and scripts/list_bosses.py prints those.  "
            f"Configured bosses: {configured}.  A boss folder needs a hand-written "
            f"{BOSS_CONFIG_NAME} (mode, state_source_path/action_endpoint, reset.boss_scene, "
            f"training.*); {BOSS_VOCABULARY_NAME} is written by scripts/extract_vocabularies.py "
            f"--write, and {BOSS_REWARD_NAME} (optional) holds this boss's reward weights.  "
            "See docs/boss_configs.md."
        )

    directory = boss_directory(name, root=root)
    document = dict(_read_yaml_mapping(config_path, "a boss configuration"))
    vocabulary_path = directory / BOSS_VOCABULARY_NAME
    if vocabulary_path.is_file():
        vocabulary = _read_yaml_mapping(vocabulary_path, "a boss vocabulary file")
        document = _merge_boss_vocabulary(
            document, vocabulary, config_path, vocabulary_path
        )
    reward_path = directory / BOSS_REWARD_NAME
    if reward_path.is_file():
        reward = _read_yaml_mapping(reward_path, "a boss reward file", empty_ok=True)
        if isinstance(reward.get("reward"), Mapping):
            reward = reward["reward"]
        document = _merge_boss_reward(document, reward, config_path, reward_path)
    return document, config_path


def load_boss_instances(
    name: str,
    *,
    root: str | Path | None = None,
) -> InstanceConfig:
    """Load and validate one boss folder as an :class:`InstanceConfig`."""
    document, _ = load_boss_document(name, root=root)
    return load_configs(document)


def as_dict(cfg: Iterable[Any] | Any) -> Any:
    """Best-effort JSON-friendly view of a config object (for diagnostics/logging)."""
    if dataclasses.is_dataclass(cfg):
        return {k: as_dict(v) for k, v in dataclasses.asdict(cfg).items()}
    if isinstance(cfg, Enum):
        return cfg.value
    if isinstance(cfg, (list, tuple, Sequence)) and not isinstance(cfg, str):
        return [as_dict(v) for v in cfg]
    if isinstance(cfg, Mapping):
        return {k: as_dict(v) for k, v in cfg.items()}
    return cfg
