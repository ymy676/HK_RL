# Reference-project comparison and reuse analysis

Scope of this document: the two projects the task authorises for inspection —

1. `E:\PythonProjects\HKRLEnv_v2` (C# Hollow Knight mod)
2. `E:\PythonProjects\OC_STORM` (Python RL research project)

Nothing else was inspected. In particular `E:\PythonProjects\debug\_mod` and the
pre-existing contents of `E:\PythonProjects\HKRLEnv` were not read, and neither
reference project was modified.

---

## 1. `HKRLEnv_v2` — the state producer

### 1.1 Architecture

A Hollow Knight BepInEx/Modding-API mod. It is **not** an RL environment: it has no
concept of steps, actions, rewards or episodes. It is a 40 Hz sampler that serialises
the parts of the game world an agent needs for a boss fight, and appends one JSON object
per sample to `rl_state.jsonl` under the game's `persistentDataPath`.

```
RLStateMod (entry point)
  └─ StateObserver  (the one persistent MonoBehaviour; DontDestroyOnLoad)
       ├─ PlayerStateReader   player block
       ├─ BossStateReader     boss + bosses[] blocks
       ├─ ThreatSystem        threats[] (hazards and telegraphs)
       ├─ TerrainSystem       terrain[] (solid axis-aligned rectangles)
       ├─ JsonlWriter         background-thread file writer
       ├─ DebugOverlay        F7 overlay (not part of the data contract)
       └─ DiscoveryLogger     rl_discovery.log (not part of the data contract)
```

### 1.2 Relevant files and classes

| file | role |
|---|---|
| `RLStateMod.cs` | mod entry point; creates the observer GameObject |
| `StateObserver.cs` | 40 Hz sampler, `BuildSample`, scene-change handling |
| `PlayerStateReader.cs` | player block + allocation-light JSON helpers (`Json` class) |
| `BossStateReader.cs` | boss selection, body AABB, control FSM, multi-boss ordering |
| `ThreatSystem.cs` | hazard membership, warning/active classification, geometry |
| `TerrainSystem.cs` | axis-aligned terrain rectangles from box and edge colliders |
| `JsonlWriter.cs` | background writer; owns the file handle |
| `tools/tail_rl_state.py` | the project's own Python tail reader (byte-offset based) |

### 1.3 Facts that matter for the environment (all verified in source)

* **Sampling rate.** `StateObserver.SamplePeriod = 0.025f` → 40 Hz of **game** time,
  gated on `Time.deltaTime` and therefore quantised to whole frames — about 35 samples a
  second in a 250 fps fight at `Time.timeScale = 1`. `dt` is the *measured* game time since
  the previous sample (`Time.time` difference), never assumed to be 1/60. Because the grid
  is game time, a game sped up to 3x emits three times as many lines per second of wall
  clock and the same number per second of fight (about 28, one frame in three); the
  `timestamp` field stays on the unscaled real clock (see
  [`multi_instance.md`](multi_instance.md)).
* **Timestamps.** `timestamp` is `Time.realtimeSinceStartup` — a **game-process** clock,
  not a wall clock. It therefore cannot be compared with `time.time()`, and freshness
  must be measured on the reader's own clock. (This is why `StateEnvelope.age_s()` uses a
  monotonic local clock.)
* **Coordinates.** Every block uses the same convention: `x`/`y` is the **world-space
  bottom-left corner** of an axis-aligned rectangle and `w`/`h` its size, taken from
  `Collider2D.bounds` (`b.min.x`, `b.min.y`, `b.size.x`, `b.size.y`).
* **File lifecycle.** `JsonlWriter` opens with `FileMode.Create` and
  `FileShare.ReadWrite | FileShare.Delete`, then keeps the handle open. Consequences:
  the file is **truncated when the mod starts**, it stays readable while the game runs,
  and `frame_id` (`Time.frameCount`) restarts with the process. The reader must detect
  truncation and reset its de-duplication state — which it does.
* **`boss` vs `bosses`.** `boss` is a legacy single-boss block (`x`,`y`,`w`,`h`,`fsm`)
  kept "so existing consumers keep working". `bosses[]` is the real list, one entry per
  live boss with `name`, body AABB, `hp` and that boss's own control-FSM state. The first
  `bosses` entry *is* what `boss` reports, ordered radiance-first then by HP then by
  instance id so a multi-boss fight does not flip order between frames.
* **`bosses[].fsm` can be JSON `null`.** `AppendBossesJson` passes `ControlState` straight
  to `Json.Str`, which emits `null` for a boss with no control FSM. The validator treats
  a null string as "no value", not as a type error.
* **`threats[].state`** is exactly `"warning"` or `"active"`. `warning` is a telegraph:
  the mod deliberately keeps a *switched-off* hazard visible through a boss wind-up, so a
  warning is explicitly **not** a confirmed live hitbox.
* **`threats[].type`** comes from `ThreatSystem.DeriveType`, which maps object names onto
  a small closed token set (`laser`, `spike`, `sword`, `orb`, `nail`, `wall`, `totem`,
  `projectile`) and otherwise falls back to a sanitised object name. Sanitisation keeps
  `[a-z0-9_]` and turns spaces into underscores.
* **`terrain[].type`** is a sanitised Unity object name — open vocabulary. The README and
  the task's sample record both show `colliders`, `bounds_cage`, `pillar_collider`,
  `invis_wall_collider`. `bounds_cage` is not documented as an arena boundary anywhere in
  the authorised sources, so the environment does **not** assume it is one.
* **No player HP anywhere.** `PlayerStateReader` emits exactly the twelve fields in the
  schema; there is no health field. Damage taken and player death are therefore **not
  derivable** from this data, and are not faked.
* **No death/victory flag.** `BuildSample` writes exactly `timestamp`, `frame_id`, `dt`,
  `player`, `boss`, `bosses`, `threats`, `terrain`. There is no episode-end signal.

> These two bullets describe the **reference** producer. The project's current producer
> also emits `player.hp`, `player.is_attacking`, `player.nail_art_type` and, in newer
> builds, optional `player_dead` / `boss_defeated` fields; see
> [`reward_and_episode.md`](reward_and_episode.md). The environment reads those fields when
> a record carries them and never invents them when it does not.
* **Only non-paused gameplay frames are sampled**, so every emitted line is a valid state.
* **The mod's own Python reader** (`tools/tail_rl_state.py`) tails by byte offset and
  rewinds when the file shrinks — the same strategy this environment's reader uses,
  extended with validation, de-duplication, ordering policy and diagnostics.

### 1.4 Scale note (documented discrepancy)

The task's representative record gives a player box of `w: 0.5, h: 1.281`, while the mod
README's example gives `w: 20.0, h: 40.0` for the same field. Both cannot describe the
same units. The authorised sources do not resolve which is current, so:

* the environment never hard-codes a world scale;
* `ObservationConfig.length_normalizer` (default `50.0`) is a **configurable** scale knob;
* `docs/observation_contract.md` records this as an open question requiring one live
  capture to settle.

---

## 2. `OC_STORM` — the reference RL environment

### 2.1 Architecture

A research codebase (ICLR 2026) implementing object-centric world models with a
transformer policy, wired together by a dynamic config system.

```
train.py / train_async.py / eval.py      entry points (--config_name selects a config)
  └─ configs/<name>.py                   Params + build(): env, feature extractor, buffer, agent
       ├─ envs/hollow_knight/build_env.py     ray.init + HKEnv.remote(...)
       │    └─ envs/hollow_knight/env_wrapper.py  HKEnv (Ray actor) + LocalAbstractHKEnv
       ├─ feature_extractor/cutie/...         screenshot -> object masks -> embeddings
       ├─ utils/replay_buffer.py              on-GPU replay buffer
       └─ agents/vector|visual|vector_visual/ world model + policy + update code
```

### 2.2 Relevant files and classes

| file | role |
|---|---|
| `envs/hollow_knight/env_wrapper.py` | `HKEnv` (Ray actor), `LocalAbstractHKEnv`, `IndependentActionSpace`, `RewardScaler`, log tailing, reward parsing |
| `envs/hollow_knight/build_env.py` | `build_hollow_knight_env` — Ray init + actor construction |
| `envs/hollow_knight/test_distance_reward.py` | offline test that drives `HKEnv` against a synthetic log without a game window |
| `train.py` | rollout loop: `env.reset()` / `env.step(action)` → replay buffer → episode logging |
| `configs/hollow_knight_*.py` | experiment assembly |
| `docs/hollow_knight.md` | setup notes; names the game version (1.5.78.11833) and the HKRLEnv mod |
| `requirements-game.txt` | game-node dependencies: `opencv-python mss keyboard numpy pygetwindow ray==2.53.0` |

### 2.3 Facts that matter

* **Observations are screenshots.** `HKEnv` captures the game window with `mss`, crops the
  border, resizes to `(1275, 711)` and converts BGR→RGB. This pipeline is explicitly out of
  scope for the new environment, which consumes structured data instead.
* **Actions are global simulated keystrokes.** `send_action` calls
  `keyboard.press(...)` / `keyboard.release(...)` on the OS. There is **no game-side
  receiver**: the action space is a set of *keys* (`["w","a","s","d","j","k","l","i"]`)
  pressed in the foreground window. `game_mod/` in the repository is **empty** — the mod
  source is only referenced by an external GitHub link.
* **Rewards come from a separate log file**, `custom_log.log`, written by the older
  `HKRLEnv` mod, parsed line-by-line for `<SceneChanged>`, `<EnemyHealthChange>`,
  `<DamageTaken>`, `<Heal>`, `<BossDistance>`. This is a *different* producer from
  `HKRLEnvV2` and a different format (step-prefixed, pipe-delimited text), not JSONL.
* **Termination** is "the scene changed back to `GG_Workshop`", with win/lose decided by
  whether the cached health was above zero. Truncation is always `False`.
* **Multi-instance** is Ray actors with `@ray.remote(resources={"env_runner": 1})`, which
  *limits* concurrency to one runner. Because the action mechanism is global keystrokes on
  a single foreground window, parallel instances are not actually isolated — the resource
  constraint is what keeps them from fighting over the keyboard.
* **Log reading** uses `tail` / `tail_until` helpers that walk backwards from EOF. This is
  the same "read the file the game is writing" integration idea the new environment uses,
  but keyed on a step counter rather than a byte offset.
* **No HP field in the JSONL producer.** OC_STORM's damage reward depends on the *old*
  mod's `<EnemyHealthChange>` lines, which `HKRLEnvV2` does not emit. The new environment
  instead reads `bosses[].hp`, which is present in the structured schema.

### 2.4 The reference's `reset`, and why this environment's differs

OC_STORM's `reset(first_run=False, wait=0)` (`env_wrapper.py:285-310`) is, in full:

1. `release_action()` — release all eight keys;
2. unless `first_run`, `time.sleep(2.0)`, focus the window, `press_and_release("w")`
   ("for standing up"), `time.sleep(2.5)`;
3. focus, `press_and_release("w")` again (entering the statue fight), `time.sleep(1)`.

Three things are worth naming, because the new environment's reset is a deliberate departure
from all three:

* **It cannot end a fight.** There is no way to abandon a fight in progress; step 2 simply
  waits two seconds and hopes the game returned to `GG_Workshop` on its own. That is only
  safe because its *termination* is "the scene changed back to `GG_Workshop`", i.e. the
  episode ends when the fight ends by itself (usually the knight dying). A reset and an
  episode end are therefore the same event seen twice, and an episode cannot be cut short.
* **It is timing, not readiness.** Every wait is a `sleep` with a number chosen by hand, and
  the scene-change helper that could have confirmed the transition is commented out
  (`wait_for_scene_change`, left in the file but unused). Nothing distinguishes "the fight
  started" from "the game was still loading".
* **`first_run` skips the game interaction entirely** on the first call, adopting whatever
  the game is already doing — because on the first call there is nothing to re-enter from.

The new environment keeps the *shape* of the third (`ResetConfig.first_reset = "attach"`)
and replaces the first two: `reset` sends a `reset` command that starts a named arena and
completes only once the fight is genuinely live (the new arena's controller has transitioned
in, the hero has finished arriving, no transition is running, input is accepted) — reporting
`releasing → entering` on the way, so a failure names a phase instead of a timeout. It states
up front what it is doing: a scene name, not a hope. Ending a fight only happens on the
return road, when the game is already returning from a death
(`BossSceneController.DoDreamReturn`, the game's own pause-menu-Exit/death path), which
reports the older `releasing → abandoning → workshop_ready → entering` trail. See
`docs/action_protocol.md` §2b.

---

## 3. Reusable components

| component | source | how it is reused |
|---|---|---|
| `dt` as a *measured* interval, not an assumed frame time | `StateObserver.cs` | `dt` is carried through as measured; nothing assumes a fixed step |
| byte-offset tailing with a rewind on shrink | `tools/tail_rl_state.py`, `JsonlWriter.cs` | the basis of `JsonlStateReader` (extended with validation, dedup, ordering, diagnostics) |
| threat phase semantics (`warning` vs `active`) | `ThreatSystem.cs` | the observation splits `threats[]` into `telegraphs` and `threats` on exactly this field |
| closed threat-type token set | `ThreatSystem.DeriveType` | seeds `ObservationConfig.threat_type_vocab` |
| terrain type tokens | mod README + task record | seeds `ObservationConfig.terrain_type_vocab` |
| boss identity/order policy (radiance first, then HP, then instance id) | `BossStateReader.CompareBosses` | informs the deterministic boss ordering and the HP-bucket keying used by the reward |
| potential-based distance shaping | `env_wrapper.py: step()` (`distance_reward_scale`, `distance_normalize_factor = 50.0`) | `RewardConfig.distance_shaping_weight` / `_normalizer`; the normaliser default is taken directly from here |
| damage normaliser (32 = one nail hit) | `env_wrapper.py: attack_normalize_factor` | `RewardConfig.damage_dealt_normalizer` |
| attack/spell action penalty idea | `env_wrapper.py: send_action` | `ActionConfig.attack_action_penalty` (off by default) |
| "unwrap the Ray actor to test offline" pattern | `test_distance_reward.py` | the same philosophy: every component is testable without the game |
| the eight-key action *shape* | `env_wrapper.py: possible_actions` | adopted directly: the environment's action space is `MultiBinary(9)` — the same eight independent binary keys, plus one `noop` mask slot this project adds (bit 8 masks the rest; the reference has no equivalent); OC_STORM's own code also labels `j`=attack and `i`=spell, but that is its custom keyboard remap, not HK's bindings (see below) |

---

## 4. Incompatible components (deliberately not reused)

| component | why not |
|---|---|
| screenshot capture (`mss`, `cv2` resize/crop) | the new environment is structured-state; the task forbids copying the image pipeline |
| global keystroke injection (`keyboard.press/release`) | the task requires direct per-instance game-side communication, not simulated global input |
| window activation / `pygetwindow` | same reason; also inherently non-isolatable across instances |
| `custom_log.log` text parsing | a different producer and format; the new schema is JSONL from `HKRLEnvV2` |
| Cutie feature extractor and segmentation masks | visual perception, out of scope |
| world model, transformer policy, PPO/update code, replay buffer | **the RL algorithm is explicitly out of scope for this phase.** `model/` implements a structured-observation actor-critic architecture (encoders + fusion + heads) written against this project's own observation contract — not a reuse of OC_STORM's visual policy — and still contains no algorithm |
| Ray actors as the isolation mechanism | Ray is a fine process model, but OC_STORM's instances are not isolated (shared keyboard/window); the new design isolates by instance id, state file and action endpoint |
| `RewardScaler`'s boss-name→entity-name table | tied to the old mod's entity naming; the new reward keys on `bosses[].name` directly |

---

## 5. Dependencies and potential conflicts

* **`HKRLEnv_v2`**: C#, Unity/BepInEx; no Python dependency. It writes JSONL and needs
  nothing from the environment side.
* **`OC_STORM`**: `torch`, `torchvision`, `einops`, `tensorboard`, `gymnasium[atari]`,
  `opencv-python`, `omegaconf`, `hydra-core`, `keyboard`, `mss`, `ray==2.53.0`,
  `pygetwindow`; Python 3.11/3.12.
* **The new environment** depends only on `numpy` and `gymnasium` (plus optional `PyYAML`
  for YAML configs and `pytest` for the suite). No conflict with either project. The separate
  `model/` package does need `torch`, but it is an optional extra and nothing under
  `hk_rl_env/` imports it, so the environment can still be installed and tested without
  OC_STORM's training stack.
* The one genuine conflict of *concept* is the action mechanism: OC_STORM assumes a single
  foreground window and global input. The new design assumes one instance per game process
  with its own state file and its own action endpoint, which the configuration validator
  enforces (no shared state source, no shared endpoint).

---

## 6. Differences in the observation and action interfaces

| aspect | OC_STORM (`HKEnv`) | This environment |
|---|---|---|
| observation | RGB screenshot array `(1275, 711, 3)` | `spaces.Dict` of fixed-shape `float32` arrays + `int8` masks |
| entity handling | object masks from a segmentation model | padding + masks over the producer's own entity lists |
| frame rate | `target_fps` (9 in the HK configs), `precise_sleep` busy-wait | driven by the producer's 40 Hz samples; no busy-wait |
| action space | 8 independent binary keys, `IndependentActionSpace` (multi-binary) | `MultiBinary(9)` over the same eight independent keys (semantic token order) plus a `noop` mask, level-based (a set bit holds until a cleared one releases it), plus per-instance input bindings |
| action transport | `keyboard.press/release` on the OS | `GameActionClient` → `Transport` → newline-delimited JSON protocol (mock / null / socket; named-pipe stub) |
| acknowledgement | none (fire and forget) | explicit request ids, ack statuses, a six-stage lifecycle, timeouts, retries, cancellation |
| reward source | parsed `custom_log.log` text lines | deltas of `bosses[].hp` plus potential-based distance shaping |
| termination | scene changed to `GG_Workshop` | `terminated` = explicit signal or opt-in boss defeat; `truncated` = limits/timeouts/replay end |
| **the reset loop** | release keys → `sleep(2.0)` → press `w` ("stand up") → `sleep(2.5)` → press `w` (enter the statue fight) → `sleep(1)`; cannot end a fight, only wait for one to end (see §2.4) | release keys → `reset` command → the fight in progress is **ended** via the game's own return path → `GG_Workshop` confirmed → a **named** arena entered → completes only when the fight is live, reporting each phase; `reset.first_reset = "attach"` keeps the reference's `first_run` behaviour |
| the first observation of an episode | whatever the game produced next | the first frame with `frame_id` strictly greater than the `frame_id` the reset's completing ack carried, so it is provably from the new fight |
| multi-instance | Ray actors, resource-limited to 1, shared global input | per-instance id/source/endpoint, validated against sharing |
| testability offline | one hand-written script | 829 automated tests across reader, observation, action spec, protocol, client, env, replay, isolation, Gymnasium, fight restarts, the RL infrastructure (transitions, replay buffer, reward manager, loss interface, training infra, sampling) and the model architecture (encoders, fusion dimensions, FSM validation, checkpoints), plus 94 C# tests of the game-side receiver |

---

## 7. Implementation plan (and what was actually built)

The plan below is what was carried out; the deliverable list at the end of
`README.md` maps each item to the module that implements it.

1. **Reader first, no coupling.** A byte-offset incremental JSONL reader with explicit
   handling for partial lines, malformed records, duplicates, out-of-order frames,
   truncation and replacement, bounded buffers and diagnostics — as a component that knows
   nothing about Gym or models. → `hk_rl_env/state/reader.py`
2. **Separate parse from validate from normalise.** JSON decoding, then type-checked
   canonicalisation into dataclasses with validity bitmasks, then observation building.
   Invalid data is never turned into a plausible value. → `state/parser.py`,
   `state/validate.py`, `state/schema.py`
3. **One source interface, three modes.** `StateSource` with live-tail, replay and mock
   implementations, so the environment never branches on mode for state handling.
   → `state/sources.py`
4. **Observation as a derived contract.** Feature segments are declared once and generate
   the space, the builder and the documentation. → `observation/spec.py`, `builder.py`
5. **Actions defined separately from transport.** Definitions and semantics in `spec.py`,
   the wire protocol in `protocol.py`, lifecycle/retry/timeout in `client.py`, and the
   carriers in `transports.py`. The socket transport is real; the game-side receiver was
   documented as missing rather than invented, and was built separately once it was in
   scope. → `action/`
6. **Environment as pure wiring.** `HollowKnightEnv` assembles the above and exposes
   `reset`/`step`/`close` with diagnostics in `info`. → `envs/hk_env.py`
7. **Per-instance isolation as a validated property.** Duplicate ids, shared state files
   and shared endpoints are rejected; mock workers prove failure containment.
   → `config.py` (`InstanceConfig.validate`), `instances.py`
8. **Everything tested offline.** No game process, no real state file, no network beyond a
   loopback socket pair inside one test. → the development test suite (not included)

Added later, once the receiver existed and the reference's reset loop had been read closely
(§2.4):

9. **An episode boundary that is a real fight.** A `reset` command (protocol v4) enters the
   named arena directly (reloading it in place when the knight is already there) and
   completes only when the fight is live — reporting `releasing → entering` so a failure
   names a phase. A return road (`releasing → abandoning → workshop_ready → entering`) is
   kept for a cold statue cache and for a game already returning from a death. The
   environment then waits for a frame strictly newer than the `frame_id` the completing ack
   carried, so the episode's first observation provably belongs to the new fight without the
   producer having to emit a `scene` field. → `action/protocol.py` (`ResetCommand`,
   `AckStatus.PROGRESS`, `RESET_PHASES`), `action/client.py` (`send_reset`,
   `wait_for_reset`), `config.py` (`ResetConfig`), `envs/hk_env.py` (`_reset_fight`,
   `_first_envelope_after`), and the separate HKRLReceiver repository (`IResetHandler`,
   `ReceiverRunner`, `HKRLSceneReset`)

### The integration gap, and what closed it

Neither authorised project contains a game-side action receiver. `OC_STORM`'s `game_mod/`
directory is empty and its own docs point at an external repository; its action mechanism
is OS-level keystrokes. `HKRLEnv_v2` is a state producer only and has no command channel.

The missing interface was:

> a Mod-side component that listens for the documented command protocol
> (`docs/action_protocol.md`) on a per-instance endpoint, applies the buttons to the game
> instance it belongs to, and returns `received` / `accepted` / `completed`
> acknowledgements.

That component is implemented in the HKRLReceiver repository — a standalone C# plugin whose
protocol layer is tested offline (including over a real loopback socket) and whose input
adapter (a MonoMod hook overlaying the game's own `InputHandler.inputActions`, plus a
recomputed `moveVector`) has since been verified live. The first run confirmed the protocol
and jump/attack and exposed a movement defect — the hero walks off a vector InControl
computes before the hook — which is now fixed and re-verified: a live probe confirmed
movement, jump and attack all move the knight.
