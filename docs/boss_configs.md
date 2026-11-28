# Per-boss configuration

A trained policy is written against one boss. A boss's Unity scene, its control-FSM states,
the hazards it spawns, the terrain it fights in, and the architecture and hyper-parameters you
want for it belong together — so they live together, in one folder per boss.

```
configs/bosses/absolute_radiance/
    config.yaml        # hand-written; no tool ever touches it
    vocabulary.yaml    # written by scripts/extract_vocabularies.py --write
    reward.yaml        # optional, hand-written: this boss's reward weights
```

None of the files mentions the others, and there is nothing to keep in sync by hand: the loader
reads them and produces one ordinary `InstanceConfig` — a boss folder is an instance
configuration with its vocabularies moved out into a generated file and, optionally, its reward
weights split out into a file of their own.

---

## 1. The two names, which are not the same name

This is the one thing to get right, because both are colloquially "the boss" and the tooling
cannot translate between them:

| name | example | where it comes from | what it configures |
|---|---|---|---|
| **producer boss name** | `absolute_radiance` | `bosses[].name` in a capture, sanitised to `[a-z0-9_]` | the folder name, `--boss`, and the FSM vocabulary |
| **Unity scene name** | `GG_Radiance` | `hk_rl_statues.json`, written by the receiver | `reset.boss_scene` — which fight to restart into |

The producer emits no scene name and the game emits no producer name, so nothing derives one
from the other. The extractor only ever knows the first, which is why it writes
`vocabulary.yaml` and leaves `reset.boss_scene` to you.

`python scripts/list_bosses.py` prints the valid scene names (it needs at least one reset to
have happened first, since the receiver writes its statue catalogue as a side effect of
starting a fight). Passing a scene name to `--boss` is a common mistake and the error message
says so explicitly and lists what is configured.

---

## 2. `config.yaml` — the hand-written half

The existing schema, unchanged: `shared:` supplies defaults, `instances:` overrides per
instance, and an optional `training:` block drives the run. `configs/bosses/hornet_boss_1` is a
complete offline example; `configs/bosses/absolute_radiance` is the live shape.

Reward weights may stay here as `shared.reward` or move to `reward.yaml` beside the file
(section 3b); either is fine, as long as a given weight is in exactly one of them.

```yaml
shared:
  log_level: INFO
  reader:
    start_at_end: true
  reset:
    enabled: true
    boss_scene: GG_Radiance   # a SCENE name — scripts/list_bosses.py prints the valid ones
    level: 0                  # Hall of Gods attunement tier
  episode:
    max_episode_steps: 2000
    decisions_per_second: 9   # per GAME second; the producer samples at 40 Hz (0 = every frame)
    game_speed: 1             # = the receiver's time_scale; 3 on a headless instance

training:
  seed: 0
  device: auto
  total_rollouts: 200

  # The network's own knobs.  Per boss, because a boss with no meaningful terrain can drop
  # its encoder entirely: no submodule, no parameters, no zero-filled placeholder.
  model:
    use_entity_encoder: true
    use_terrain_encoder: true
    entity_pooling: attention   # attention (default) | mlp
    attention_heads: 4
    dropout: 0.1

  ppo: { ... }                # unchanged; docs/training.md section 8
  sampling: { ... }
  eval: { ... }
  instance_roles: { absolute_radiance_0: train }

instances:
  - instance_id: absolute_radiance_0
    mode: live
    state_source_path: '...\rl_state.jsonl'
    action_transport: socket
    action_endpoint: '127.0.0.1:8765'
```

**`training.model` is new** and is the only schema addition. It carries the architecture's
free knobs: the switches (`use_entity_encoder`, `use_terrain_encoder`, `use_gru`), the boss
representation switch (`use_boss_set_encoder`, off by default; on for a fight with several
simultaneously present bosses), the entity pooling mode (`entity_pooling`), `attention_heads`
and `dropout`. The layer widths are *not* settable — they are the mandated architecture and
`ModelConfig.validate()` rejects anything else, so a typo cannot quietly change the network.

The model's **observation contract is not settable here at all.** It is taken from the training
instances (`shared.observation`, plus the generated vocabularies), which is the same rule the
model has always followed: it derives every vocabulary and feature width from the contract the
environment actually emits rather than duplicating it. Setting `training.model.observation` is
a loud error rather than a second source of truth that could drift.

---

## 3. `vocabulary.yaml` — the generated half

Written by the extractor, in the style of the other generated files in this repo (a GENERATED
header saying what wrote it and how to re-run it):

```
python scripts/extract_vocabularies.py <capture> --boss absolute_radiance --write
```

A fight whose producer names its entities separately (the Godhome Mantis Lords use
`mantis_lord` and `mantis_lord_s1/s2/s3`) needs their FSM states unioned, because the
producer orders them by HP and any of them can become the model's primary:

```
python scripts/extract_vocabularies.py <capture> --boss mantis_lord \
    --also-boss mantis_lord_s1,mantis_lord_s2,mantis_lord_s3 \
    --name battle_sisters --write
```

`--name` is the folder (and the `--boss` label for training); `--also-boss` adds a producer
name to the frame scope and to the FSM union. A zero-box/null-FSM producer placeholder is
never a live boss and never enters the vocabulary; see
[`reward_and_episode.md`](reward_and_episode.md#boss-identity-and-the-damage-bucket).

The file is generated, but **the rewrite is scoped to a marked region**:

```yaml
observation:
  # --- generated: scripts/extract_vocabularies.py --write ---
  # source: C:\...\rl_state.jsonl
  # 8314 lines, 8314 parsed, 0 malformed; 1194 frames matched (boss 'absolute_radiance')
  boss_fsm_vocab: ["Casting", "Rage Comb", ...]
  threat_type_vocab: ["nail", "spike", "cloud_hazard", "laser", "hero_hurter"]
  terrain_type_vocab: ["bounds_cage", "chunk_0_1", "chunk_0_2"]
  # --- end generated ---
  #
  # NOTE: "Laser" came from the unnamed primary `boss` block, not from absolute_radiance.
```

Everything outside the markers survives a re-run, which is what makes the file usable for the
judgement calls the extractor deliberately refuses to make — "`Laser` is probably a hazard
object; include it or not", "these three terrain names are a subset of thirty-nine chunk
names". Those notes sit next to the data they are about, and the next extraction does not
delete them. Re-running an unchanged capture produces a byte-identical file, so a diff means
something changed.

The region is *also* rewritten into a file that has no markers yet: a hand-started file with a
top-level `observation:` gets the markers inserted after it. A file with only one of the two
markers is refused rather than guessed at — rewriting the wrong span would silently drop
hand-written content.

---

## 3b. `reward.yaml` — the optional reward split

The same flat `RewardConfig` format `configs/reward.yaml` documents (a single `reward:` wrapper
is accepted too), scoped to one boss:

```yaml
# +0.01 per step whose action holds no button at all.
noop_reward_weight: 0.01

# This boss's hit costs 2 HP; -0.5 * 2 / 2.0 = -0.5 per hit.
damage_taken_penalty: 0.5
damage_taken_normalizer: 2.0
```

Nothing is generated or rewritten here — it is an ordinary hand-written file, and the loader
treats it as `shared.reward` written out of line. Its point is that reward tuning changes far
more often than the fight's scene or the model's switches, so it gets its own diffable file and
its own review. Omit it and everything falls back to `shared.reward` / the library defaults.

---

## 4. How the files become one configuration

`load_boss_document(name)` reads `config.yaml`, then merges `vocabulary.yaml`'s `observation:`
mapping into `shared.observation`, then merges `reward.yaml` (if present) into `shared.reward`.
Each merge is additive and one-directional — no other section is touched — so everything else is
exactly what the hand-written file said.

A key set in **both** `config.yaml` and one of its siblings is an error, not a precedence rule:

```text
observation.boss_fsm_vocab is set in both .../config.yaml and .../vocabulary.yaml;
.../vocabulary.yaml is generated, so remove it from .../config.yaml

reward.damage_taken_penalty is set in both .../config.yaml and .../reward.yaml;
.../reward.yaml is this boss folder's reward file, so remove it from .../config.yaml
```

The alternative — "the sibling wins" — would be exactly the silent substitution the rest of
this project refuses, and the failure mode is bad: the file you edited would look authoritative
and be ignored. One weight lives in one place.

If `vocabulary.yaml` is missing the folder still loads; the contract is then whatever
`config.yaml` says, which with the shipped defaults means the placeholder FSM vocabulary
`("none",)`. That is a usable state to *check* a configuration in, and not a usable state to
train in — the model refuses a real boss state it has no slot for.

If `reward.yaml` is missing the folder still loads too: `shared.reward` is then whatever
`config.yaml` says, and omitted weights keep the library defaults (every penalty is `0.0`, so a
term can be implemented, measured and logged while staying off — see
[`docs/reward_and_episode.md`](reward_and_episode.md)).

---

## 5. The workflow

```bash
# 1. Put the knight in the Hall of Gods, then catalogue the arena scene names.
python -m hk_rl_env.cli reset --boss absolute_radiance      # any scene name will do
python scripts/list_bosses.py                               # -> the real scene names

# 2. Write config.yaml by hand: mode, paths, reset.boss_scene, training.*
#    (there is a checklist printed for you if only the vocabulary file exists)
#    Optionally split this boss's reward weights into reward.yaml beside it.

# 3. Record a capture of the fight, then enumerate its vocabularies into the folder.
python scripts/extract_vocabularies.py --boss absolute_radiance --write

# 4. Check the effective configuration without building anything.
python -m training.cli describe-config --boss absolute_radiance

# 5. Train.
python -m training.cli train --boss absolute_radiance
```

A folder written for mock use — `reset.enabled: false`, like `hornet_boss_1` — is not
live-ready on its own.  The multi-instance launcher converts it to live and injects the fight
reset, but only when it is told the scene:

```bash
python scripts/live_launch.py --boss hornet_boss_1 --boss-scene GG_Hornet_1
```

Without a scene (from `--boss-scene` or the folder's own `reset.boss_scene`) it refuses,
because the alternative is a run that trains in `GG_Workshop` and never meets the boss.

`--boss` resolves to `configs/bosses/<name>/`; `--config <path>` still loads any single file,
and the two are mutually exclusive so neither silently wins. `reset`, `extract_vocabularies.py`
and the training CLI all take the same `--boss` name, so the three steps cannot drift apart.

`describe-config` prints the resolved architecture explicitly, which is the cheap way to confirm
a switch took effect:

```text
model architecture:
  encoders (fusion concatenation order): player, boss, entity
  fusion input width: 384
  entity pooling: attention, attention heads: 4, dropout: 0.2
  boss_fsm_vocab (5 token(s)): ['Evade Antic', 'Laser', 'Dash Antic', 'Idle', 'Strike']
```

---

## 6. What a boss folder does *not* do

* **It does not invent anything.** `--write` writes vocabularies and nothing else. It will not
  guess a scene name (it has never seen one) and it will not choose hyper-parameters. A folder
  with only `vocabulary.yaml` is reported as incomplete, with the checklist.
* **It does not make bosses share a model.** Each folder names its own architecture, so two
  bosses with different encoder switches produce models with different fusion widths and
  different fingerprints. A checkpoint from one is refused by the other, by name.
* **It does not change the environment.** Only `shared.observation` is merged from the
  generated file and only `shared.reward` from the reward file; every other section is the
  hand-written one, read by the environment's own loader.
