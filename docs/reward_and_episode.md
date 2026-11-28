# Reward and episode lifecycle

## 1. What the data actually supports

The producer schema (`StateObserver.BuildSample` in `HKRLEnv_v2`) writes
`timestamp`, `frame_id`, `dt`, `player`, `boss`, `bosses`, `threats`, `terrain`. Newer
builds also emit the optional `player_dead` / `boss_defeated` outcome fields when those
events occur; the reader consumes them only when a record actually carries them. From that:

| quantity | available? | where |
|---|---|---|
| boss HP | **yes** | `bosses[].hp` (int) |
| boss body geometry | **yes** | `bosses[].x/y/w/h` |
| boss control-FSM state | **yes** | `bosses[].fsm` (may be JSON `null` / `"none"`) |
| player geometry and abilities | **yes** | `player.*` |
| **player HP** | **yes** | `player.hp` (int masks) |
| **player attacking state** | **yes** | `player.is_attacking` (bool), `player.nail_art_type` (token) |
| **player soul** | **yes** | `player.mp` (int) |
| hazards and telegraphs | **yes** | `threats[].state` = `warning` / `active` |
| solid terrain rectangles | **yes** | `terrain[]` |
| **deaths / wins** | **newer builds: explicit** | `player_dead` / `boss_defeated`; older builds have neither, so the derived HP rule remains the opt-in fallback |
| **scene name** | **no** | not emitted by this mod |
| entity ids / velocities | **no** | not emitted |

`player.hp` / `player.is_attacking` / `player.nail_art_type` were added to the producer to
make damage-taken and whiffs measurable; `player.mp` already existed. Nothing unavailable is
approximated or faked. The 2026-11-26 capture also carries the explicit death/win fields, so
termination uses them when present and falls back to the derived rules otherwise (see §3).

---

## 2. Reward components

Every component is weighted in `RewardConfig` and reported separately in
`info['reward']`, so the total is always decomposable.

| component | formula | status |
|---|---|---|
| `damage_dealt` | `weight * Σ max(0, prev_hp[b] - cur_hp[b]) / normalizer` over boss HP buckets | **available and tested.** The primary reward. |
| `damage_taken` | `-abs(penalty) * (prev_player.hp - cur_player.hp) / normalizer` | available and tested; measured from `player.hp`; **on for `hornet_boss_1`** via its `reward.yaml` (−0.5 per 2-mask hit) |
| `boss_defeat` | `weight * (#buckets whose last reported hp ≤ 0 and which then left the array)` | available; **weight defaults to 0** |
| `distance_shaping` | `weight * (prev_closest_distance - cur_closest_distance) / normalizer` | available and tested; potential-based |
| `distance_band` | `weight * (Φ(cur) - Φ(prev))`, `Φ(d) = -max(0, abs(d - preferred) - tolerance)` | available; **weight defaults to 0**; flat inside the band |
| `whiffed_attack` | `-abs(penalty) * (#attack runs that landed no boss damage within the window)` | available and tested (mock + synthetic); **live-unverified in a real fight** |
| `whiffed_spell` | `-abs(penalty) * (#soul-spending casts that landed no boss damage within the window)` | available and tested (mock + synthetic); **live-unverified in a real fight** |
| `step_penalty` | `-abs(step_penalty)` per environment step | available; default 0 |
| `noop_reward` | `+abs(noop_reward_weight)` when the action holds **no** button (the `noop` slot set, or an empty vector) | available and tested; default 0; **pays every held-still step**, so keep it small |
| `state_timeout_penalty` | `-abs(state_timeout_penalty)` when no fresh observation arrived | available; default 0 |
| `action_failure_penalty` | `-abs(action_failure_penalty)` when the transport reported a failure | available; default 0 |
| `action_penalty` | `-abs(attack_action_penalty)` when the action vector differs from the previous one and sets the `attack` or `spell` bit | available; default 0 |
| player death | — | no death *reward term*; the explicit `player_dead` field terminates the episode. Damage-triggered resets use `episode.terminate_on_player_damage` |
| explicit dodge reward | — | **not implemented**: it would need a per-threat identity or a reliable hit signal, neither of which exists |

Every term is reported **raw, weighted and as a total** in `info['reward']` (the `raw` key
holds the underlying quantity, the top-level keys are the weighted values). See
[`docs/rl_infrastructure.md`](rl_infrastructure.md) for the manager and the whiff window.

Where the weights come from: a boss folder may carry its own `reward.yaml`, which the loader
merges into `shared.reward` ([`docs/boss_configs.md`](boss_configs.md) §3b). Weights not set
there fall back to `shared.reward` in `config.yaml`, then to the dataclass default.
`configs/reward.yaml` is the standalone reference set — the same format, useful on its own
(`load_reward_config`, `describe-reward`) and as something to copy from — but a training run
launched with `--boss` reads the boss folder, not that file.

Defaults: `damage_dealt_weight = 1.0`, `damage_dealt_normalizer = 32.0`,
`distance_shaping_weight = 0.1`, `distance_shaping_normalizer = 50.0`, and **everything else
`0.0`** (the terms are implemented and available; the defaults keep the whole thing inert
until a config turns a term on). The two normalisers are taken from OC_STORM's Hollow Knight
configuration (`attack_normalize_factor = 32`, `distance_normalize_factor = 50.0`), which uses
the same units. `configs/reward.yaml` supplies a recommended non-zero set.

### Damage taken

Computed from the **real** `player.hp` delta: `-abs(damage_taken_penalty) * hp_lost /
damage_taken_normalizer`, and only when **both** frames reported an HP. A missing `hp` is "no
measurement", never a fabricated hit, and healing (an HP increase) is never negative damage.

### Whiffs (empty attacks and spells)

A whiff must be a *verifiable* event, not a single-frame guess. The rule:

1. An **attack event** is a *run* of `player.is_attacking == true` frames, or a run of a
   non-`none` `player.nail_art_type`. Consecutive `true` (or the same art with no `none`
   between) is **one** attack, not one per frame.
2. A **spell cast** is a drop in `player.mp` (soul is spent by a spell).
3. Either opens a pending whiff; it is charged only if **no boss-damage event follows within
   `whiff_window_steps` steps**. A hit inside the window satisfies it.

So a whiff is charged from observable events (the attack/cast and the absence of a damage
delta), never from one observation in isolation.

### Boss identity and the damage bucket

`bosses[]` carries no entity id. Damage is therefore bucketed by the producer's sanitised
`name`:

* the bucket's HP is the **sum** over every live entry sharing that name. Summing measures
  damage landed on any member; the earlier `max` rule measured only the highest-HP member,
  so a low-HP sibling could hide every hit landed on it;
* the per-name **count** is tracked too, and a delta is counted only when the count is
  unchanged between the two frames. A member appearing or leaving moves the sum without a
  hit, so that frame is not damage;
* if `bosses[]` is empty but the single `boss` block carries an `hp`, that becomes the
  `__primary_boss__` bucket;
* a `bosses[]` entry with a zero box and a JSON-null FSM is the producer's scene
  placeholder, not a boss. `CanonicalState.live_bosses` filters it (and entries without a
  usable box) from observation, reward and episode logic. This matters for the Godhome
  Mantis Lords, whose producer emits such a `boss` entry between phases; treating it as a
  boss would light `has_boss` at the world origin and make the boss encoder reject the
  frame.

This is a heuristic, and it is documented rather than hidden. A delta is only counted when
**both** frames reported an HP for that bucket and the group size is the same, so a bucket
appearing or disappearing never manufactures a damage event.

### Boss defeat

A bucket counts as defeated when its last reported HP reached **≤ 0** *and* it then left the
array. A boss that merely disappears is **not** treated as defeated: the mod also drops
bosses from `bosses[]` on a scene change, so a disappearance alone proves nothing. Because
it is a derived signal, `boss_defeat_weight` defaults to `0` and the corresponding
termination (`episode.terminate_on_boss_defeat`) defaults to `False`.

**Removal defeat (opt-in fallback).** The 2026-11-26 Sisters of Battle capture initially
showed each sister leaving `bosses[]` at 560 HP, never at 0. That was a producer bug: a
Mantis Lord prefab carries two enabled `HealthManager`s (a real pool and a constant shell),
and the old `BossStateReader` reported the largest **current** hp, so the shell pinned the
reading (560 for a sister, 500 for the phase-one lord). The 2026-11-27 fix tracks per-manager
seen maxima, prefers the manager that has actually lost hp, and reports that manager's
current hp, which reaches 0. `reward.boss_defeat_on_removal: true` remains as a fallback for
a kill the 2 Hz boss rescan misses between samples: it counts a group that lost a member
between two **non-empty** frames as a defeat of that member. The non-empty guard keeps a
player death, a scene change and the final kill from paying it; those empty the whole set,
and the win is paid by the explicit `boss_defeated` signal. The reward term is still
`boss_defeat`, so metrics and the `defeated_bosses` diagnostics are unchanged.

### Distance shaping

Potential-based on the closest live boss distance: `weight * (prev - cur) / normalizer`. It
is applied only when **both** frames report a usable player box, at least one usable boss
box, and the **same live boss set**; a boss appearing or leaving moves the nearest distance
without the player moving, so that frame is skipped rather than credited as a phantom
approach. Because it is potential-based it does not change the optimal policy — it only
speeds up approach. The baseline is primed by `reset()`, so the first step measures a real
delta rather than a jump from "nothing".

---

## 3. Episode lifecycle

Gymnasium's distinction is preserved exactly:

* **`terminated`** — a genuine terminal event of the environment.
* **`truncated`** — an external limit stopped the episode.

### Termination signals

| reason | source | default |
|---|---|---|
| `player_dead` | explicit `player_dead` field on a record | enabled **if present** |
| `boss_defeated` | explicit `boss_defeated` field on a record | enabled **if present** |
| `external_signal` | explicit `external_signal` / `episode_reset` field | enabled **if present** |
| `boss_defeated` (derived) | last HP reached ≤ 0 and the boss then left `bosses[]` | **opt-in** (`episode.terminate_on_boss_defeat`) |
| `player_damaged` | the player's HP fell between two step observations | **opt-in** (`episode.terminate_on_player_damage`) |

`player_damaged` makes "take a hit" the episode boundary: the episode terminates on the
first lost mask and the fight is restarted, rather than waiting for death. Only a *fall*
counts -- healing (HP up) and frames without a usable `player.hp` do not terminate. If the
same step also carries the explicit `player_dead` signal, `player_dead` wins and is
reported instead; a fall to zero without that signal is reported as `player_damaged`.

The "explicit field" signals come from
`hk_rl_env.state.validate.OPTIONAL_SIGNAL_FIELDS` (`scene`, `player_dead`,
`boss_defeated`, `episode_reset`, `paused`, `external_signal`). The producer's
`FightOutcomeTracker` emits `player_dead` and `boss_defeated` and latches them across the
return to `GG_Workshop`; the remaining fields are the documented extension point, and mock
mode uses them. Every field is read *only when actually present*, so a missing field is
never treated as a death or a victory.

**To enable real death/victory detection, the mod must add the fields.** Nothing in the
environment can substitute for that.

### Truncation reasons

| reason | condition |
|---|---|
| `step_limit` | `episode_step >= episode.max_episode_steps` |
| `time_limit` | wall-clock episode budget exceeded (`max_episode_seconds > 0`) |
| `state_timeout` | no fresh observation this step and `on_state_timeout == truncate` (default) |
| `replay_exhausted` | replay file can no longer yield a frame |
| `closed` | the environment was closed |
| `worker_stopped` | reserved for a stopped mock worker |

`info['episode']` carries `{terminated, truncated, reason, boss_defeated, player_dead,
external}`. The reason is the most specific one that applies; checks run in the order
explicit terminal signals → external signals → derived defeat → limits.

---

## 4. State synchronisation in one step

`step(action)` performs, in order:

1. **Validate** the action id. An invalid id raises before anything is transmitted.
2. Record the **previous envelope** — the observation the action was chosen from.
3. Tell the state source which action is being applied (mock mode uses this; file sources
   ignore it).
4. **Submit** the command, wait for an ack within `ack_timeout_s`, and record
   `request_id`, stage, ack status, timeout and failure in `info['action']`.
5. **Advance** the state, requiring a *strictly newer* frame (`frame_id`, else
   `timestamp`, else object identity). If none arrives within `step_timeout_s`, the
   configured policy applies (default: truncate).
6. **Promote** the command to `observed` only if a genuinely newer frame was read.
7. **Reward** the transition from the previous canonical state to the current one.
8. **Episode verdict** from the frame's signals plus the configured limits.
9. **Build** the observation and the `info` dict.

Guarantees:

* A cached observation is **never** returned as if it were a new transition.
  `info['observation_is_new']` is `False`, `info['stale']` is `True`, and the same previous
  observation is returned explicitly flagged. With `on_state_timeout = flag` the caller
  sees exactly that; with `truncate` (default) the episode ends instead.
* Nothing blocks indefinitely. Every wait is bounded by `step_timeout_s` (state) or
  `ack_timeout_s` (action), both measured on an injectable clock, so the timeout paths are
  unit-tested deterministically rather than by sleeping.
* Freshness uses the reader's own monotonic clock, because the producer's `timestamp` is
  `Time.realtimeSinceStartup` — a game-process clock that cannot be compared with wall
  time.

### Decision pacing

The producer samples at 40 Hz (`StateObserver.SamplePeriod = 0.025f`, quantised to whole
frames — about 35 samples a second in a 250 fps fight); the policy does not have to decide
that often. `episode.decisions_per_second` (default `0` = decide on every new frame) makes
the environment keep reading frames until that much **game time** has passed since the
previous decision, then act on the newest one it has seen. The frames in between are
dropped: the observation, the reward deltas and the episode verdict are all computed between
*decision* frames, so a skipped frame contributed nothing but wall time. The action is
level-based, so the held buttons keep applying across the skipped frames — the game runs at
full rate, only the policy is slower.

The schedule advances by one interval from the previous *target*, not from the frame that
satisfied it. A 40 Hz frame grid cannot hit 1/9 s evenly, so anchoring on the last decision
would round every gap up to 0.125 s (8 decisions/s); anchoring on the target keeps the
long-run average at the requested rate, alternating four- and five-frame gaps. A game that
stalled (the target fell behind the frame clock) re-phases instead of firing a catch-up
burst, and `reset()` re-phases so the first step of an episode decides immediately.

Live sources only: mock and replay hand over one frame per read and always decide on every
frame, and a producer that writes no `timestamp` cannot be paced.

Two things to keep in mind when the rate is not the producer's natural one:

* Step-counted terms (`step_penalty`, `noop_reward`, `whiff_window_steps`) are per
  **decision**, so at 9 decisions/s they apply 45% as often as at 20.
* `max_episode_steps` and the collector's `target_transitions` are counts of decisions, so
  the same number now covers a longer stretch of fight and takes longer to collect.

#### When the game itself runs faster

`episode.game_speed` (default `1`) says how much *fight* time one second of the producer's
clock covers. It is the receiver's `time_scale`: the headless instances of a live run hold
`Time.timeScale` at 3 (`scripts/live_launch.py --time-scale`), which is how training spends
a third of the wall-clock time on the same amount of fighting. The pacing converts with it —
`decisions_per_second` stays a rate per **game** second, so `game_speed: 3` with
`decisions_per_second: 9` decides every 1/27 s of producer time. Getting the two out of step
changes the pace by exactly that factor; the live launcher writes both from one
`--time-scale`, so a launched run cannot drift.

The producer samples on **game** time (`Time.deltaTime`), so the density per second of fight
does not depend on the multiplier: at 1x a 40 Hz target lands on every seventh frame (~35
samples/s), at 3x the same 0.025 s of game time lands on every third frame (~28 samples per
fight second, ~83 per second of producer clock). A decision therefore acts on a frame up to
about 36 ms of fight old at 3x against about 28 ms at 1x — comfortably inside the 111 ms
decision interval — and has about three samples to choose from. What does grow is the stream
itself: three times the lines per second of wall clock, so three times the JSON the reader
parses and three times the file growth per second (per fight, the same).
