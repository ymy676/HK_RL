# Enumerating the closed vocabularies

The observation encodes every categorical field as a **closed-vocabulary one-hot**: a token
has a slot only if it is listed in `ObservationConfig`, and a token that is not listed lights
**no** slot. There is no "unknown" entry and no feature hashing — that is a deliberate
property of the contract (see [`observation_contract.md`](observation_contract.md)), and it
means the lists must be filled in before training.

This document explains what has to be enumerated, how to enumerate it from a real capture,
what the extractor found in the live Absolute Radiance capture, and what that result does and
does not prove.

Tool: [`scripts/extract_vocabularies.py`](../scripts/extract_vocabularies.py)

---

## 1. What must be enumerated, and what happens if you don't

| field | vocabulary | unknown token → | in the model |
|---|---|---|---|
| `bosses[].fsm` | `boss_fsm_vocab` | no slot lit | **raises `FSMValidationError`** |
| `threats[].type` | `threat_type_vocab` | no slot lit | benign: zero type embedding |
| `terrain[].type` | `terrain_type_vocab` | no slot lit | benign: zero type embedding |
| `player.nail_art_type` | `nail_art_vocab` | no slot lit | benign: zero embedding |
| `player.facing` | not configurable (fixed in `builder.py`: `left`, `right`) | no slot lit | benign |
| `player.state` | not configurable (fixed in `builder.py`: `idle`, `running`, `airborne`) | no slot lit | benign |
| `threats[].state` | fixed phase order (`warning`, `active`) | kept as a threat, phase slot all-zero | benign |

The model's **singular** boss row is the **primary live boss**: the primary `bosses[]` entry
when the producer reports the array (its control FSM and HP), and the singular `boss` block
only for legacy frames without `bosses`. That is why `boss_fsm_vocab` is enumerated over
`bosses[].fsm`; the block's capitalized action labels are a different token space and are
never encoded. A model built with `use_boss_set_encoder: true` reads **every** live
`bosses[]` row instead, so for a multi-entity fight the vocabulary must be the union over
all of the fight's producer names: the producer orders them by HP, and any of them can be
the primary in the singular path. Use `--also-boss` (below) rather than one `--boss` run per
name, so the frame scope — and therefore the threat and terrain lists — is the whole fight.

Only the **boss FSM** is strict. That asymmetry is on purpose: a hazard type the model has not
seen is still a hazard (position and geometry carry the meaning), whereas an unknown boss FSM
would be a *wrong* state label, and mapping it onto a real state would feed the policy a false
observation. So the FSM list must be complete for the boss under test; a missing state is a
loud failure, by design.

Two consequences of the lists being closed:

* **Order is identity.** A category's index is its position in the tuple, so reordering or
  inserting a token changes every index after it. Fix the list once and keep it.
* **The list is part of the model's identity.** Changing `boss_fsm_vocab` changes the boss
  input width (`7 + len(vocab)`) and the FSM fingerprint, so existing checkpoints are rejected
  rather than silently loaded into a differently-indexed model — see
  [`model_architecture.md`](model_architecture.md) §6.

---

## 2. The tool

```bash
# the live producer's file, scoped to one boss
python scripts/extract_vocabularies.py --boss absolute_radiance --yaml

# an explicit capture file
python scripts/extract_vocabularies.py <capture.jsonl>

# machine-readable, for a script
python scripts/extract_vocabularies.py --json > vocab.json

# straight into the boss's configuration folder — the usual way
python scripts/extract_vocabularies.py --boss absolute_radiance --write
```

| option | meaning |
|---|---|
| `path` (positional) | the JSONL capture; defaults to `hk_rl_env.config.DEFAULT_STATE_PATH` |
| `--boss NAME` | restrict to frames in which this boss name appears in `bosses[]`; with `--write`, also the boss folder to write into unless `--name` is given |
| `--also-boss NAME` | another producer name in the same fight (repeatable or comma-separated); its frames join the scope and its FSM states join `boss_fsm_vocab` |
| `--name FOLDER` | folder for `--write`, and the label for a group; defaults to `--boss` |
| `--sort count\|name` | order of the printed and written vocabularies (default `count`, most frequent first) |
| `--limit N` | stop after N matched frames |
| `--yaml` | also print the `shared.observation` YAML block |
| `--json` | machine-readable output instead of the report |
| `--write` | write the vocabularies into `configs/bosses/<boss>/vocabulary.yaml` |
| `--bosses-root PATH` | root of the per-boss folders (default `configs/bosses`) |

`--write` needs a selected target, so it refuses when several bosses were seen and neither
`--boss` nor `--name` was given — the FSM list is per fight and there is no sensible default.
`--name` lets a multi-entity fight be written to one folder (for example
`--boss mantis_lord --also-boss mantis_lord_s1,mantis_lord_s2,mantis_lord_s3 --name
battle_sisters`). It rewrites only the marked region of the target file, so notes you added
next to the generated lists survive; see [§4](#4-applying-the-result) and
[`boss_configs.md`](boss_configs.md).

### What it reports

* **Bosses seen**, with the frame count for each, plus how many frames carried the singular
  (unnamed) `boss` block — a compatibility view reported for diagnostics; the model encodes
  the primary `bosses[]` entry's control FSM.
* **Boss FSM states** for the selected boss, with counts, and a separate count for the
  singular `boss` block. The two are printed separately on purpose: the block's `fsm` can be
  a threat *action label* (`Laser`), not a control state, so a value the named boss never
  reported is not silently merged into `boss_fsm_vocab`.
* **A warning** when an in-scope boss reported no FSM at all (JSON `null`): a present boss
  with a usable box lights no slot and the model will reject it. The producer's zero-box
  `boss` placeholder is not a boss (`CanonicalState.live_bosses` filters it) and is not
  warned about; see [`reward_and_episode.md`](reward_and_episode.md#boss-identity-and-the-damage-bucket).
* **Threat types** (`state == "active"`), **telegraph types** (`state == "warning"`) and
  **types with an unrecognised phase**, kept apart because the contract distinguishes them.
* **Terrain types.**
* **Ready-to-paste** `boss_fsm_vocab` / `threat_type_vocab` / `terrain_type_vocab` tuples, and
  with `--yaml` the equivalent configuration block.

### How it reads the file

It runs each line through the environment's own pipeline — `parse_line` → `validate_record` —
so a token it counts is exactly a token the observation builder would encode, and a value it
skips (wrong type, malformed entity) is one the builder would also drop. A malformed or
truncated line is counted, never fatal; a partial trailing line (the game is still appending)
shows up in the malformed count.

### How it scopes to a boss — and the limit of that

The producer schema carries **no entity id and no entity-to-boss link**, so a hazard cannot be
attributed to the boss that spawned it. The scope is therefore the **frame**: with
`--boss NAME`, hazards and terrain are collected only from frames in which that boss is
present, which in practice is that boss's fight. That is the strongest scoping the data
supports, and it is what the report says it is doing.

A capture also only ever shows states that *occurred*. Treat the output as evidence of what
the boss can emit, not as proof that the list is complete: a state that happens once in twenty
fights may simply be missing from your capture. Re-run the extractor after any new session and
diff.

---

## 3. Worked example: the Absolute Radiance capture

Real numbers from a live capture (8,314 frames, scanned in ~4.5 s) scoped to
`--boss absolute_radiance` (1,194 frames):

```
boss_fsm_vocab = (
    "Casting", "Rage Comb", "Arena 1 Idle", "A1 Tele", "A1 Cast End",
    "A1 Cast Antic", "A1 Tele 2", "First Tele", "Rage1 Start", "Rage1 Tele",
    "Init", "Rage1 Antic", "Intro Recover",
)                                   # 13 states

threat_type_vocab = ("nail", "spike", "cloud_hazard", "laser", "hero_hurter")
terrain_type_vocab = ("bounds_cage", "chunk_0_1", "chunk_0_2")
```

Three findings worth acting on:

1. **The singular `boss` block is always present, and a zeroed one is absence.** In the 1,059
   frames where `bosses[]` is empty, the block is exactly
   `{"x":0,"y":0,"w":0,"h":0,"fsm":"none"}`. That is the producer's no-boss sentinel, not a
   boss with an FSM token: the environment encodes those frames as `has_boss == 0`, and
   `"none"` does not belong in `boss_fsm_vocab`.
2. **The singular block's `fsm` can be a threat action label, not a control state.** In the
   current capture it reports `Laser` for 519 frames while `bosses[0].fsm` stays `Casting`.
   The extractor prints the two token sets separately on purpose. The model encodes the
   primary `bosses[]` entry's control FSM — the space `boss_fsm_vocab` is enumerated over — so
   `Laser` does not belong in the list either.
3. **The real `terrain.type` is not the placeholder set.** Across the whole capture it is
   dozens of distinct values, mostly per-scene object names such as `chunk_1_0`, `chunk_0_6`,
   `chunk_1_4` — not the `colliders` / `pillar_collider` / `bounds_cage` /
   `invis_wall_collider` names in the shipped default. `terrain_type_vocab` has to be
   enumerated **per scene**, and the shipped default is wrong for a real capture. This is
   benign rather than fatal (an unlisted terrain type lights no slot), but the terrain
   encoder's type embedding learns nothing while it is wrong. Whether to enumerate chunk
   names, or to map them to a smaller set of collision classes, is a modelling decision that
   needs your call — the extractor reports what the producer emits, it does not choose a
   taxonomy.

**Verified end to end.** The current live capture (4,455 frames, 3,396 with the boss present)
and the 39 control states in `configs/bosses/absolute_radiance/vocabulary.yaml` play back
through the environment and the model with:

| counter | total |
|---|---:|
| `unknown_boss_fsm` | 0 |
| FSM rejections (`FSMValidationError`) | 0 |
| `unknown_threat_types` | 0 |
| frames with `bosses[]` empty (`has_boss = 0`) | 1,059 |
| frames with a live boss | 3,396 |

So the control-state and threat lists are sufficient for this capture. The terrain row is the
concrete measure of finding 3 above: many frames' terrain lights no type slot, which is
benign but means the type embedding learns little until the list is enumerated per scene.

---

## 4. Applying the result

`--write` puts the vocabularies where training reads them — the boss's own configuration
folder:

```bash
python scripts/extract_vocabularies.py <capture> --boss absolute_radiance --write
```

That writes `configs/bosses/absolute_radiance/vocabulary.yaml`, which
`python -m training.cli train --boss absolute_radiance` loads together with the hand-written
`config.yaml` beside it. The generated file supplies the vocabularies; `config.yaml` supplies
the scene, paths, architecture and hyper-parameters; the loader merges them into one ordinary
`InstanceConfig`. The layout, the merge rule and the full workflow are in
[`boss_configs.md`](boss_configs.md).

If you are configuring an environment and a model in Python instead, the rule is unchanged: use
the **same** `ObservationConfig` for both, or they will disagree about widths and a checkpoint
will fail its fingerprint check.

```python
from hk_rl_env.config import EnvConfig, Mode, ObservationConfig
from hk_rl_env.envs.hk_env import HollowKnightEnv
from model import ModelConfig, HollowKnightActorCritic

observation = ObservationConfig(
    boss_fsm_vocab=(
        "Casting", "Rage Comb", "Arena 1 Idle", "A1 Tele", "A1 Cast End",
        "A1 Cast Antic", "A1 Tele 2", "First Tele", "Rage1 Start", "Rage1 Tele",
        "Init", "Rage1 Antic", "Intro Recover", "none", "Laser",
    ),
    threat_type_vocab=("nail", "spike", "cloud_hazard", "laser", "hero_hurter"),
    terrain_type_vocab=("bounds_cage", "chunk_0_1", "chunk_0_2"),
)

env = HollowKnightEnv(EnvConfig(mode=Mode.LIVE, state_source_path=..., observation=observation))
model = HollowKnightActorCritic(ModelConfig(observation=observation))
```

Or in a standalone YAML file (the env's own loader coerces `*_vocab` keys to tuples), then
derive the model from the loaded config with `ModelConfig(observation=loaded_config.observation)`
so the two cannot drift:

```yaml
shared:
  observation:
    boss_fsm_vocab:
      ["Casting", "Rage Comb", "Arena 1 Idle", "A1 Tele", "A1 Cast End", "A1 Cast Antic",
       "A1 Tele 2", "First Tele", "Rage1 Start", "Rage1 Tele", "Init", "Rage1 Antic",
       "Intro Recover", "none", "Laser"]
    threat_type_vocab: ["nail", "spike", "cloud_hazard", "laser", "hero_hurter"]
    terrain_type_vocab: ["bounds_cage", "chunk_0_1", "chunk_0_2"]
```

`configs/bosses/absolute_radiance/vocabulary.yaml` is this capture's result, already written in
that form.

---

## 5. Checking that you got it right

1. **Run the environment and read the counters.** `info["observation_stats"]` reports
   `unknown_boss_fsm`, `unknown_threat_types`, `unknown_terrain_types` and
   `unknown_threat_states` per step. Any non-zero `unknown_boss_fsm` means a frame your model
   will reject — the state is missing from the vocabulary.
2. **Let the model tell you.** A missing FSM state raises `FSMValidationError` naming the
   offending one-hot vector, its batch position, the vocabulary in index order and where the
   vocabulary comes from. That error *is* the completeness check.
3. **Re-scan after each session.** Cheap (~5 s for 8k frames) and the diff is the honest
   answer to "is the list still complete?".

---

## 6. What this does not cover

* **Facing, movement state and threat phase** are fixed in the observation code, not
  configurable, so the extractor does not list them. A producer token outside those fixed sets
  lights no slot — visible as an all-zero one-hot rather than an error. Widening them is a
  contract change, not a configuration change.
* **Terrain taxonomy.** The extractor reports the raw `terrain.type` strings; deciding whether
  per-scene chunk names should be collapsed into a handful of collision classes is a modelling
  decision.
* **Completeness.** A capture is evidence, not proof (see §2).
* **Boss identity.** Names are matched as the producer spells them, exactly; the extractor does
  not normalise case or whitespace.
