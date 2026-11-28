"""Generate ``docs/observation_contract.md`` from the observation spec.

The feature table is produced by ``ObservationSpec.describe()``, so the documentation
cannot drift from the code: if a segment changes, regenerating this file changes the
table.  Run after any change to :mod:`hk_rl_env.observation.spec`.

    python scripts/generate_observation_docs.py
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hk_rl_env.config import ObservationConfig  # noqa: E402
from hk_rl_env.observation.spec import make_spec  # noqa: E402

OUT = ROOT / "docs" / "observation_contract.md"

HEADER = """# Observation contract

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

"""

FOOTER = """
## What is deliberately absent

* **No velocity, acceleration or time-to-impact.** The schema has no entity ids, so a
  per-entity delta across frames cannot be attributed reliably. Nothing is fabricated.
* **No player HP, damage-taken or death feature.** The producer emits no player health
  field (see `docs/reward_and_episode.md`).
* **No world bounds or arena normalisation.** `bounds_cage` appears in terrain data, but
  no authorised source documents it as an arena boundary, so it is treated as an ordinary
  rectangle.
* **No learned encoder, embedding or attention.** This phase defines the data contract
  only.
"""


def main() -> None:
    spec = make_spec(ObservationConfig())
    space = spec.observation_space()

    lines: list[str] = [HEADER]
    lines.append("| array | shape | dtype |\n|---|---|---|")
    for key, sub in space.spaces.items():
        lines.append(f"| `{key}` | `{tuple(sub.shape)}` | `{sub.dtype}` |")
    lines.append("")
    lines.append(
        f"Derived dimensions: `player={spec.player_dim}`, `boss={spec.boss_dim}`, "
        f"`threat={spec.threat_dim}` (shared by `threats` and `telegraphs`), "
        f"`terrain={spec.terrain_dim}`."
    )
    lines.append("")

    for array in ("player", "boss", "bosses", "threats", "telegraphs", "terrain"):
        rows = [row for row in spec.describe() if row["array"] == array]
        if not rows:
            continue
        lines.append(f"### `{array}`")
        lines.append("")
        lines.append("| index | segment | size | range | notes |")
        lines.append("|---|---|---|---|---|")
        for row in rows:
            rng = f"[{row['low']}, {row['high']}]"
            kind = " *(one-hot)*" if row["one_hot"] else ""
            doc = str(row["doc"]).replace("|", "\\|")
            lines.append(
                f"| {row['start']} | `{row['segment']}`{kind} | {row['size']} | {rng} | {doc} |"
            )
        lines.append("")

    lines.append(FOOTER)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} ({len(spec.describe())} feature segments)")


if __name__ == "__main__":
    main()
