# Observation contract

<!-- GENERATED FILE -- edit hk_rl_env/observation/spec.py and re-run
     `python scripts/generate_observation_docs.py`.  Do not edit by hand. -->

The environment exposes structured numeric observations, never screenshots.  This file
is the public contract a future model is written against: shapes, dtypes, bounds,
units, missing-value behaviour and mask conventions.

## Conventions

**Shapes are stable.** Every array has a fixed shape that does not depend on how many
entities a frame happens to contain.  Entity counts are carried by masks, never by the
shape of an array.

**Masks.** `boss_mask`, `threat_mask`, `telegraph_mask` and `terrain_mask` are
`MultiBinary` arrays of `int8`.  `1` marks a real entity, `0` marks padding.  An empty
entity list is therefore an all-zero mask, which is a valid observation.  These are
*observation* masks; they are not action masks (see `docs/action_protocol.md`).

**Padding rows are all-zero.** A padded row of `bosses`, `threats`, `telegraphs` or
`terrain` is exactly `0.0` in every feature, so a mask of `0` and a row of zeros always
agree.

**Geometry.** Offsets and lengths are divided by `ObservationConfig.length_normalizer`
and then clipped to `[-position_clip, position_clip]`.  The producer's convention is
world-space `x`/`y` at the rectangle's bottom-left corner with `w`/`h` the size, taken
from `Collider2D.bounds` — see `docs/reference_comparison.md`.  Distances and offsets are
computed from those rectangles; no velocity, collision event or damage semantic is
invented.

**Units are not fully resolved.** The mod README's example and the task's sample record
disagree about the world scale (player `w: 20.0` vs `w: 0.5`).  `length_normalizer` is
therefore a configuration knob, defaulting to `50.0` world units, which is the value
OC_STORM uses to normalise the same units (`env_wrapper.py: distance_normalize_factor`).
It must be calibrated against one live capture before training.

**Missing values.** A field that was absent or of the wrong type becomes `0.0` in the
feature.  The observation carries **no** separate validity or missing-value signal: a field
that was absent looks the same as a real zero.  The canonical state and `info` still record
the issues behind each frame (`info['state']['issues']`).

**Categorical fields are one-hot over a closed vocabulary, never ordinal.** `facing`,
`player.state`, `threat.state` and the entity type/FSM fields use one-hot vectors over a
configured vocabulary (`threat_type_vocab`, `terrain_type_vocab`, `boss_fsm_vocab`) with
**no trailing "unknown" slot**.  The vocabulary is meant to be the complete set of tokens
the field can take; a value outside it lights no slot at all and is counted in
`info['observation_stats']`.  A missing value and an out-of-vocabulary value both light no
slot.

**Entity selection is deterministic and independent of JSON order.** Entities are sorted
by distance from the player, then by label, then by geometry, and the first `max_*` are
kept.  Ties are broken by content, never by array position, so the same frame always
produces the same observation regardless of the order the producer happened to emit.

**Overflow.** When a list exceeds its cap, the surplus is dropped,
`info['observation_stats']['overflow']` reports the count, and the environment logs a
rate-limited warning.  Truncation is never silent.

## Splitting `threats[]`

The producer reports hazards and telegraphs in one `threats[]` array, distinguished by
`state`:

* `state == "warning"` → the **telegraphs** array.  A warning is a hazard the game has
  switched off during a wind-up; it is explicitly **not** a confirmed live hitbox.
* `state == "active"` → the **threats** array.
* any other value → the **threats** array, with no `state` slot lit and a counter
  incremented.  An unrecognised phase is never promoted to a confirmed threat.

The observation does **not** attempt to associate a telegraph with a later active threat:
the schema carries no stable entity id, so matching coordinates would be guessing.

## Arrays


| array | shape | dtype |
|---|---|---|
| `boss` | `(7,)` | `float32` |
| `boss_mask` | `(4,)` | `int8` |
| `bosses` | `(4, 7)` | `float32` |
| `player` | `(24,)` | `float32` |
| `telegraph_mask` | `(16,)` | `int8` |
| `telegraphs` | `(16, 17)` | `float32` |
| `terrain` | `(24, 11)` | `float32` |
| `terrain_mask` | `(24,)` | `int8` |
| `threat_mask` | `(16,)` | `int8` |
| `threats` | `(16, 17)` | `float32` |

Derived dimensions: `player=24`, `boss=7`, `threat=17` (shared by `threats` and `telegraphs`), `terrain=11`.

### `player`

| index | segment | size | range | notes |
|---|---|---|---|---|
| 0 | `boss_rel_dx` | 1 | [-4.0, 4.0] | Boss centre x minus player centre x, / length_normalizer. 0 if no boss. |
| 1 | `boss_rel_dy` | 1 | [-4.0, 4.0] | Boss centre y minus player centre y, / length_normalizer. 0 if no boss. |
| 2 | `boss_rel_dist` | 1 | [-4.0, 4.0] | Centre-to-centre distance to the primary boss, / length_normalizer. |
| 3 | `width` | 1 | [-4.0, 4.0] | Player AABB width, / length_normalizer. |
| 4 | `height` | 1 | [-4.0, 4.0] | Player AABB height, / length_normalizer. |
| 5 | `facing_onehot` *(one-hot)* | 2 | [0.0, 1.0] | facing: [left, right]. |
| 7 | `state_onehot` *(one-hot)* | 3 | [0.0, 1.0] | movement state: [idle, running, airborne]. |
| 10 | `flag_can_dash` | 1 | [0.0, 1.0] | HeroController.CanDash(). |
| 11 | `flag_can_dark_dash` | 1 | [0.0, 1.0] | Shadow dash available. |
| 12 | `flag_can_jump` | 1 | [0.0, 1.0] | Grounded or double jump available. |
| 13 | `flag_wall_touching` | 1 | [0.0, 1.0] | Touching a wall. |
| 14 | `flag_invincible` | 1 | [0.0, 1.0] | Invulnerable this frame. |
| 15 | `mp_norm` | 1 | [0.0, 1.0] | PlayerData.MPCharge / mp_normalizer, clipped. |
| 16 | `flag_is_attacking` | 1 | [0.0, 1.0] | 1.0 while the hero is performing a nail swing (player.is_attacking). |
| 17 | `nail_art_onehot` *(one-hot)* | 4 | [0.0, 1.0] | Charged nail art one-hot over the configured closed vocabulary nail_art_vocab ([none, great_slash, cyclone_slash, dash_slash]); a value outside it lights no slot. |
| 21 | `pos_x` | 1 | [-4.0, 4.0] | Absolute world x of the player AABB, / length_normalizer. The world origin is not documented, so this is a raw scaled coordinate, not a normalised position. |
| 22 | `pos_y` | 1 | [-4.0, 4.0] | Absolute world y of the player AABB, scaled. |
| 23 | `charge_norm` | 1 | [0.0, 1.0] | Normalised nail-art charge progress from `player.charge` (`nailChargeTimer / nailChargeTime`, clipped). 1.0 = fully charged; 0.0 = not charging. |

### `boss`

| index | segment | size | range | notes |
|---|---|---|---|---|
| 0 | `rel_dx` | 1 | [-4.0, 4.0] | Boss centre x minus player centre x, scaled. |
| 1 | `rel_dy` | 1 | [-4.0, 4.0] | Boss centre y minus player centre y, scaled. |
| 2 | `rel_dist` | 1 | [-4.0, 4.0] | Centre-to-centre distance to the player, scaled. |
| 3 | `width` | 1 | [-4.0, 4.0] | Boss body AABB width, scaled. |
| 4 | `height` | 1 | [-4.0, 4.0] | Boss body AABB height, scaled. |
| 5 | `has_boss` | 1 | [0.0, 1.0] | 1.0 when a live boss is present in this slot. |
| 6 | `fsm_vocab_onehot` *(one-hot)* | 1 | [0.0, 1.0] | Control-FSM state name one-hot over the configured closed vocabulary boss_fsm_vocab. The singular `boss` row carries the primary `bosses[]` entry's control state; the singular `boss` block is used only for legacy frames without a `bosses` array. A state outside the vocabulary lights no slot. |

### `bosses`

| index | segment | size | range | notes |
|---|---|---|---|---|
| 0 | `rel_dx` | 1 | [-4.0, 4.0] | Boss centre x minus player centre x, scaled. |
| 1 | `rel_dy` | 1 | [-4.0, 4.0] | Boss centre y minus player centre y, scaled. |
| 2 | `rel_dist` | 1 | [-4.0, 4.0] | Centre-to-centre distance to the player, scaled. |
| 3 | `width` | 1 | [-4.0, 4.0] | Boss body AABB width, scaled. |
| 4 | `height` | 1 | [-4.0, 4.0] | Boss body AABB height, scaled. |
| 5 | `has_boss` | 1 | [0.0, 1.0] | 1.0 when a live boss is present in this slot. |
| 6 | `fsm_vocab_onehot` *(one-hot)* | 1 | [0.0, 1.0] | Control-FSM state name one-hot over the configured closed vocabulary boss_fsm_vocab. The singular `boss` row carries the primary `bosses[]` entry's control state; the singular `boss` block is used only for legacy frames without a `bosses` array. A state outside the vocabulary lights no slot. |

### `threats`

| index | segment | size | range | notes |
|---|---|---|---|---|
| 0 | `rel_dx` | 1 | [-4.0, 4.0] | Threat centre x minus player centre x, scaled. |
| 1 | `rel_dy` | 1 | [-4.0, 4.0] | Threat centre y minus player centre y, scaled. |
| 2 | `rel_dist` | 1 | [-4.0, 4.0] | Centre-to-centre distance to the player, scaled. |
| 3 | `width` | 1 | [-4.0, 4.0] | Threat AABB width, scaled. |
| 4 | `height` | 1 | [-4.0, 4.0] | Threat AABB height, scaled. |
| 5 | `angle_sin` | 1 | [-1.0, 1.0] | sin of the producer angle field (degrees). The producer normalises the angle to [0, 360). |
| 6 | `angle_cos` | 1 | [-1.0, 1.0] | cos of the producer angle field. |
| 7 | `state_onehot` *(one-hot)* | 2 | [0.0, 1.0] | phase: [warning, active]. 'warning' is a telegraph, not a confirmed live hitbox. |
| 9 | `type_vocab_onehot` *(one-hot)* | 8 | [0.0, 1.0] | Sanitised type token one-hot over the configured closed vocabulary threat_type_vocab. A type outside the vocabulary lights no slot. |

### `telegraphs`

| index | segment | size | range | notes |
|---|---|---|---|---|
| 0 | `rel_dx` | 1 | [-4.0, 4.0] | Threat centre x minus player centre x, scaled. |
| 1 | `rel_dy` | 1 | [-4.0, 4.0] | Threat centre y minus player centre y, scaled. |
| 2 | `rel_dist` | 1 | [-4.0, 4.0] | Centre-to-centre distance to the player, scaled. |
| 3 | `width` | 1 | [-4.0, 4.0] | Threat AABB width, scaled. |
| 4 | `height` | 1 | [-4.0, 4.0] | Threat AABB height, scaled. |
| 5 | `angle_sin` | 1 | [-1.0, 1.0] | sin of the producer angle field (degrees). The producer normalises the angle to [0, 360). |
| 6 | `angle_cos` | 1 | [-1.0, 1.0] | cos of the producer angle field. |
| 7 | `state_onehot` *(one-hot)* | 2 | [0.0, 1.0] | phase: [warning, active]. 'warning' is a telegraph, not a confirmed live hitbox. |
| 9 | `type_vocab_onehot` *(one-hot)* | 8 | [0.0, 1.0] | Sanitised type token one-hot over the configured closed vocabulary threat_type_vocab. A type outside the vocabulary lights no slot. |

### `terrain`

| index | segment | size | range | notes |
|---|---|---|---|---|
| 0 | `nearest_dx` | 1 | [-4.0, 4.0] | Nearest point of the rectangle to the player centre, minus the player centre, x component, scaled. Clamped into the rectangle. |
| 1 | `nearest_dy` | 1 | [-4.0, 4.0] | As nearest_dx, y component. |
| 2 | `center_dx` | 1 | [-4.0, 4.0] | Rectangle centre minus player centre, x, scaled. |
| 3 | `center_dy` | 1 | [-4.0, 4.0] | Rectangle centre minus player centre, y, scaled. |
| 4 | `width` | 1 | [-4.0, 4.0] | Rectangle width, scaled. |
| 5 | `height` | 1 | [-4.0, 4.0] | Rectangle height, scaled. |
| 6 | `edge_dist` | 1 | [-4.0, 4.0] | Edge-to-edge distance from the player rectangle to this rectangle (0 when overlapping), scaled. |
| 7 | `type_vocab_onehot` *(one-hot)* | 4 | [0.0, 1.0] | Sanitised terrain name one-hot over the configured closed vocabulary terrain_type_vocab. A name outside the vocabulary lights no slot. |


## What is deliberately absent

* **No velocity, acceleration or time-to-impact.** The schema has no entity ids, so a
  per-entity delta across frames cannot be attributed reliably. Nothing is fabricated.
* **No player HP, damage-taken or death feature in the observation.** Player HP *is* in
  the producer schema (`player.hp`) and drives the reward and the optional
  `terminate_on_player_damage` boundary, but it is deliberately not a model input — it was
  removed from the observation on 2026-10-25, so health reaches the agent only through the
  reward. See `docs/reward_and_episode.md`.
* **No world bounds or arena normalisation.** `bounds_cage` appears in terrain data, but
  no authorised source documents it as an arena boundary, so it is treated as an ordinary
  rectangle.
* **No learned encoder, embedding or attention.** This phase defines the data contract
  only.
