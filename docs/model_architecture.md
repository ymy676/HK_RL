# Model architecture

The actor-critic network for the Hollow Knight structured-state environment. **This is the
network only**: no PPO, no rollout collection, no advantage estimation, no reward, no
training loop. It consumes the environment's structured observation (never a screenshot)
and returns raw action logits and a state value.

```
structured observation  (Gymnasium Dict: player, boss, threats, telegraphs, terrain + masks)
        │
        ├── PlayerEncoder  ──────────────► 128 ┐
        ├── BossEncoder    ──────────────► 128 │   always present
        ├── EntityEncoder  ──────────────► 128 │   if use_entity_encoder   (threats + telegraphs)
        └── TerrainEncoder ──────────────►  64 ┘   if use_terrain_encoder
                                              │
                                    concatenation (enabled encoders only, in that order)
                                              │
                                    FusionMLP: Linear(448|384|320|256, 256) → ReLU
                                               → Dropout(0.1) → Linear(256, 512) → ReLU
                                              │
                                       fused vector [B, 512]
                                              │
                                    shared GRU(512 → 512)          if use_gru
                                       (hidden [layers, B, 512])
                                              │
                                       recurrent vector [B, 512]
                                        ┌─────┴─────┐
                              Actor head│           │Critic head
                    Linear(512,128)→ReLU│           │Linear(512,128)→ReLU
                          Linear(128, 9)│           │Linear(128, 1)
                                        ▼           ▼
                              action_logits[B,9]  state_value[B,1]
```

With a sequence input `[B, T, ...]`, every block above runs on `[B*T, ...]` (the encoders are
frame-local) and the GRU runs over the `T` axis; the outputs become `[B, T, 9]` and
`[B, T, 1]`. The heads' input width stays 512 whether or not the GRU is enabled.

`model/` layout:

```
model/
  config.py              ModelConfig -- validated architecture configuration
  vocabularies.py        the authoritative FSM vocabulary, index and fingerprint rules
  contract.py            FeatureLayout -- which observation column is which feature
  validation.py          input errors and every shape/dtype/mask/finiteness check
  encoders/
    categorical.py       OneHotProjection -- explicit categorical encoding of a one-hot
    player_encoder.py    PlayerEncoder
    boss_encoder.py      BossEncoder (strict FSM validation)
    entity_encoder.py    EntityEncoder (shared by threats and telegraphs)
    terrain_encoder.py   TerrainEncoder
  fusion.py              FusionMLP
  actor_critic.py        HollowKnightActorCritic
  checkpoint.py          save/restore with explicit compatibility rejection
```

---

## 1. Interfaces

```python
from model import ModelConfig, HollowKnightActorCritic

model = HollowKnightActorCritic(ModelConfig())
action_logits, state_value, hidden = model(observation)

# A sequence of T decisions is one call; the hidden state is caller-owned.
action_logits, state_value, hidden = model(sequence_observation, hidden)
```

| call | input | output |
|---|---|---|
| `player_encoder(player_obs)` | `[B, 24]` | `[B, 128]` |
| `boss_encoder(boss_obs)` | `[B, 8]` | `[B, 128]` |
| `entity_encoder(threats, telegraphs, threat_mask, telegraph_mask, context)` | `[B,16,17]`, `[B,16,17]`, `[B,16]`, `[B,16]`, `[B,256]` | `[B, 128]` |
| `terrain_encoder(terrain_obs, terrain_mask)` | `[B,24,11]`, `[B,24]` | `[B, 64]` |
| `fusion(x)` | `[B, 448/384/320/256]` | `[B, 512]` |
| `model(obs, hidden=None)` | one frame | `(action_logits[B,9], state_value[B,1], hidden[L,B,512])` |
| `model(obs, hidden=None)` | a sequence `[B,T,...]` | `(action_logits[B,T,9], state_value[B,T,1], hidden[L,B,512])` |

`hidden` is `None` when `use_gru=False`. With the GRU on and `hidden=None`, the model starts
from a zero state; `initial_hidden(batch_size)` returns that zero tensor, so a caller can
carry it explicitly. The uncalled variants are unchanged: the encoders and the Fusion MLP
still take a flattened `[B, ...]` batch, which is what a sequence call passes internally.

The boss feature width is `7 + len(boss_fsm_vocab)`; with the shipped placeholder vocabulary
(`("none",)`) that is 8, and it grows as the vocabulary is enumerated. `context` is the
concatenation of the Player and Boss representations (`[B, 256]`).

**Action output.** The environment's action space is `MultiBinary(9)`: the eight
independent button keys in `hk_rl_env.action.spec.ACTION_BUTTONS` plus the `noop` mask, so
`num_actions` is 9 and the actor head emits **nine independent logits** — one per slot.
There is no categorical action table. The mask is applied when the action is resolved, not
by the network: nothing in the head knows that bit 8 overrides the other eight. The model
returns raw logits and applies no activation; the `training/` package's Bernoulli policy turns
them into independent probabilities.

---

## 1a. Recurrence and hidden state

The shared GRU gives the model memory across decisions. `ModelConfig` controls it:

| field | default | meaning |
|---|---|---|
| `use_gru` | `True` | construct and run the shared GRU between Fusion and the heads |
| `gru_hidden_dim` | `512` | fixed, equal to the Fusion output so the heads keep a 512-wide input |
| `gru_layers` | `1` | `nn.GRU` depth |
| `gru_dropout` | `0.0` | between GRU layers only; rejected when `gru_layers == 1` |

* `forward(obs, hidden=None)` returns `(logits, value, hidden_out)` **always**. A one-frame
  observation returns `[B, 9]`/`[B, 1]`; a `[B, T, ...]` sequence returns `[B, T, 9]`/
  `[B, T, 1]`. `hidden_out` is `[layers, B, 512]`, or `None` when the GRU is off.
* The hidden state is a **function argument**, never a module attribute. A caller carrying
  it between steps owns it; several environments can therefore drive the same model
  concurrently. `initial_hidden(batch_size)` returns the zero state.
* A sequence call is mathematically identical to feeding its frames one at a time with the
  returned hidden state — the tests assert this to `1e-6`.
* `use_gru=False` is the original frame-local network: the fused vector goes straight to the
  heads, `hidden_out` is `None`, and passing a hidden state is an error rather than being
  silently ignored.

`training.BernoulliPolicy` mirrors this: `PolicyStep` carries the `hidden_in` and
`hidden_out` CPU tensors, `act(..., hidden=...)` threads them through, and the PPO rollout
stores them per transition. See [`training.md`](training.md) for the sequence minibatching
and reset rules.

---

## 2. What each encoder reads

The model reads features **by name** through the environment's own contract
(`hk_rl_env.observation.spec.make_spec`), so it cannot silently read the wrong column:

* **Player** — continuous: boss-relative offsets/distance, player box, absolute scaled
  position, `mp_norm`, and `charge_norm` (nail-art charge progress); categorical one-hots:
  facing, movement state, nail art; flags: dash, dark dash, jump, wall contact, invincibility,
  `is_attacking`.
* **Boss** — by default the **primary live boss** only (the environment's `boss` row, built
  from the primary `bosses[]` entry -- its control FSM and HP -- or from the singular `boss`
  block only for legacy frames with no `bosses` array). Continuous: relative
  offsets/distance, box; flag: `has_boss`; categorical: the control-FSM one-hot. Neither
  the boss's HP nor the player's is an input column — both were removed on 2026-10-25;
  health reaches the agent only through the reward.
  **Multi-boss fights:** `use_boss_set_encoder: true` replaces that path with a
  `BossSetEncoder` that reads every live row of `bosses` and mean-pools their per-row
  embeddings (mask-aware, permutation-invariant) into the same 128-wide Boss slot. Each row
  runs the same strict per-boss FSM validation; a row whose `has_boss` disagrees with
  `boss_mask` is rejected. The switch is off by default so existing single-boss checkpoints
  keep their exact parameter names.
* **Entity** (shared) — threats and telegraphs concatenated into one sequence. Continuous:
  relative offsets/distance, box, `angle_sin`/`angle_cos`; categorical: phase one-hot and
  type one-hot; plus an explicit **source flag** (0 = threat, 1 = telegraph) so a
  warning-stage telegraph is never confused with a confirmed live hitbox.
* **Terrain** — continuous: nearest-point/centre offsets, box, `edge_dist`; categorical:
  type one-hot.

The environment already normalises geometry (`length_normalizer`), MP and HP. The model does
**not** re-normalise: it introduces no second convention.

Categorical fields are never treated as scalars. Each closed-vocabulary one-hot is passed
through its own `OneHotProjection` (a bias-free linear map — exactly the embedding lookup a
one-hot performs), so a category has its own learned vector. An all-zero one-hot — the
contract's encoding for a missing or out-of-vocabulary token — maps to the zero vector: it
says "no category", it does not invent one.

---

## 3. FSM validation

The boss FSM is the one field with a strict contract.

* The vocabulary is **`ObservationConfig.boss_fsm_vocab`** — the same tuple the observation
  builder one-hots against, so the environment and the model cannot disagree about order or
  index. A category's index is its position in the tuple.
* A **present** boss (`has_boss == 1`) must have **exactly one** FSM slot lit.
  * Zero slots lit → `FSMValidationError`: the value is missing or outside the vocabulary.
    The message prints the offending one-hot vector, its batch position, the vocabulary in
    index order, and the vocabulary's source.
  * More than one slot lit, or a value outside `{0, 1}` → `FSMValidationError`.
  * There is **no UNK entry and no fallback index**. An invalid value is never mapped onto a
    real state.
* An **absent** boss (`has_boss == 0`) is not a missing value: the row must be all-zero (the
  contract's padding convention) and the encoder uses a dedicated learned *no-boss* vector,
  reachable only through `has_boss == 0`.

> **Blocker — the vocabulary must be supplied.** The producer emits a PlayMaker
> `ActiveStateName`, and the complete closed set is *scene-specific* (a boss's states are
> scene data, not code), so it is not derivable from the project's authorised sources. The
> shipped default (`ObservationConfig.boss_fsm_vocab == ("none",)`) is a placeholder, and
> the model does **not** fabricate a vocabulary. Until it is enumerated, a real boss state
> lights no slot and the model raises — the intended loud failure.
>
> ```python
> from hk_rl_env.config import ObservationConfig
> from model import ModelConfig, HollowKnightActorCritic
>
> observation = ObservationConfig(boss_fsm_vocab=(
>     "Idle", "Evade Antic", "Dash Antic", "Attack Antic", "Recover", "Stun",
> ))
> model = HollowKnightActorCritic(ModelConfig(observation=observation))
> ```
>
> The index order is the tuple order and is stable for a given vocabulary. Changing the
> vocabulary changes the boss input width and every FSM index, so it is part of the model's
> identity and is recorded in a checkpoint.
>
> **Enumerating it.** `scripts/extract_vocabularies.py` reads a real `rl_state.jsonl` (through
> the environment's own `parse_line` → `validate_record` pipeline, so it counts exactly what
> the builder would encode) and writes the vocabularies into that boss's configuration folder:
>
> ```bash
> python scripts/extract_vocabularies.py --boss absolute_radiance --write
> ```
>
> That produces `configs/bosses/absolute_radiance/vocabulary.yaml`, which the loader merges
> into the observation contract — so the environment and the model are written against the
> same lists by construction. `training.model` in the neighbouring `config.yaml` is where the
> encoder switches live. Without `--write` the tool prints ready-to-paste tuples and YAML
> instead (`--yaml`, `--json`).
>
> It reports the boss FSM states, the threat types split into `active` (threats) and
> `warning` (telegraphs) plus any unrecognised phase, and the terrain types — scoped to
> **frames in which the named boss is present**, because the schema carries no
> entity-to-boss id and a hazard cannot be attributed to the boss that spawned it. It also
> counts frames where a boss reported no FSM (`null`) or where a token fell outside the list.
>
> Two caveats it surfaces in the live Absolute Radiance capture: the producer emits
> `"none"` as an FSM token for a boss with no control FSM, and the terrain `type` field is
> not the small placeholder set — it carries per-scene object names (e.g. `chunk_0_1`), so
> `terrain_type_vocab` must be enumerated per scene too. An unrecognised *terrain* or
> *threat* type lights no slot and is benign (counted in `info['observation_stats']`); only
> the boss FSM is strict and raises.
>
> Full guide, including what the extractor found in the live capture and what it does not
> prove: [`vocabulary_enumeration.md`](vocabulary_enumeration.md), and for the folder layout
> [`boss_configs.md`](boss_configs.md).

---

## 4. The switches, and the four Fusion widths

`use_entity_encoder` (one switch for **both** threats and telegraphs), `use_terrain_encoder`
and `use_gru` are independent. When an encoder is disabled it is **not constructed**,
**not run**, contributes **no parameters**, and its observation keys are **not required**;
nothing zero-filled is appended. `use_gru` does not change the Fusion width — it adds or
removes the recurrent layer after it and leaves the four widths below untouched.

`use_boss_set_encoder` is a representation switch on the always-present Boss slot, not a
fourth optional encoder: it replaces the singular-boss module with a set encoder whose
output is still `[B, 128]`, so none of the Fusion widths below changes. It does change
which modules exist and which observation keys the forward requires (`bosses`/`boss_mask`
instead of `boss`), so it is part of the model's identity and a checkpoint written under one
setting is refused under the other.

| Entity | Terrain | Fusion input | `fusion.net[0].in_features` |
|---|---|---:|---:|
| on | on | 448 | 448 |
| on | off | 384 | 384 |
| off | on | 320 | 320 |
| off | off | 256 | 256 |

The four configurations are instantiated the same way — only the switches change:

```python
HollowKnightActorCritic(ModelConfig(use_entity_encoder=True,  use_terrain_encoder=True))
HollowKnightActorCritic(ModelConfig(use_entity_encoder=True,  use_terrain_encoder=False))
HollowKnightActorCritic(ModelConfig(use_entity_encoder=False, use_terrain_encoder=True))
HollowKnightActorCritic(ModelConfig(use_entity_encoder=False, use_terrain_encoder=False))
```

In a training run the switches come from the configuration rather than from code — per boss, so
one boss can drop an encoder another keeps:

```yaml
training:
  model:
    use_entity_encoder: true
    use_terrain_encoder: false   # -> fusion input 384
    use_boss_set_encoder: true   # read every live bosses[] row (multi-boss fights)
    entity_pooling: attention    # attention | mlp
    attention_heads: 4           # only used by the attention pooler
    dropout: 0.1
```

`entity_pooling`, `attention_heads` and `dropout` are settable there too; the layer widths are
not, and `ModelConfig.validate()` rejects anything off the mandated specification.

`entity_pooling` chooses how the entity encoder aggregates its per-entity embeddings, at
construction time:

| value | aggregation | modules |
|---|---|---|
| `attention` (default) | one query per row, projected from `[player ; boss]`, over the entity sequence | `query_projection` + `nn.MultiheadAttention` |
| `mlp` | mask-aware mean over real entities, fused with `[player ; boss]` by `Linear(128+256, 128) → ReLU` | `pool_projection` |

Both produce `[B, 128]`, both use the learned empty-entity vector for a row with no entities,
and both are invariant to padding. The choice selects modules, so it is part of the model's
identity and a checkpoint from one is refused under the other. With `mlp`, `attention_heads`
is unused (and is therefore not required to divide `entity_dim`). The model's
observation contract is *not* settable — it is taken from the environments the run drives, so
the model cannot be built against a contract the environment does not emit. See
[`boss_configs.md`](boss_configs.md).

The switches are never changed at runtime and never depend on a frame's contents. The
output interface is identical for all four:

```python
action_logits, state_value, hidden = model(obs)   # [B, 9], [B, 1], [L, B, 512]
```

---

## 5. Empty entities and padding

An observation may contain zero threats, zero telegraphs or zero terrain.

* The entity encoder gives the batch rows with no entities at all a **learned
  empty-entity vector**; an all-masked sequence is never fed to attention, which would
  produce NaN, and the mean pooler never divides by zero. Output is always `[B, 128]` and
  finite.
* The terrain encoder uses a **mask-aware mean** over real rectangles only, and a learned
  empty-terrain vector when there are none. Output is always `[B, 64]`.
* Padded rows must be exactly zero (the contract says so) and are validated as such; the
  mask keeps them out of attention and pooling. Moving an entity between slots does not
  change the pooled output, in either pooling mode.

An empty sequence is **not** the same as the encoder being disabled.

---

## 6. Checkpoints

```python
from model import save_model_checkpoint, load_model_checkpoint, load_model_state

save_model_checkpoint(model, "ckpt.npz", step=1000)
loaded = load_model_checkpoint("ckpt.npz")      # rebuilds the architecture, loads weights
loaded.model.eval()

step = load_model_state(existing_model, "ckpt.npz")   # validates, then strict-loads
```

A checkpoint stores the `state_dict` (as arrays, in the project's framework-free container)
plus: the full `ModelConfig` (including both encoder switches, `use_gru` and the GRU
widths, and the observation contract), `num_actions`, the FSM vocabulary **and** its
fingerprint, an observation-schema fingerprint, and one architecture fingerprint over all of
it. The checkpoint format is **version 3** (version 2 added the GRU; version 3 widened the
PPO-facing vector to 512 and added the `charge_norm` column); the GRU's parameters are
ordinary `state_dict`
entries and round-trip automatically. The per-step hidden state is *not* persisted — it is
transient caller state, and every rollout starts from zero.

Loading never does a permissive partial load. `load_model_state` rejects, with a message
naming the difference: a different encoder switch, a different FSM vocabulary, a different
action count, a different observation contract, or tensors that do not fit
(`strict=True`). The environment carries no explicit observation-schema version string, so a
stable hash of the contract's machine-readable description stands in for one.

---

## 7. Validation

Every forward pass checks, before any arithmetic: required keys for the selected
configuration, batch consistency, rank, feature width, dtype, finiteness, mask shape,
binary-valued flags and one-hots, the all-zero padding convention, and FSM membership. A
malformed input raises `ModelInputError` (or `FSMValidationError`) with the offending value
and its context — the model never coerces a bad frame into a plausible one.

---

## 8. Checking the model

The development test suite is not included in this repository. To exercise the model
without a game, build it from a configuration and run it on mock environment frames:

```bash
python -m hk_rl_env.cli run-mock --config configs/mock_single.yaml --steps 5
python -m training.cli train --config configs/train_mock.yaml --rollouts 1
```

---

## 9. A synthetic CPU example

```python
import numpy as np
import torch

from hk_rl_env.config import ObservationConfig
from hk_rl_env.observation.spec import make_spec
from model import ModelConfig, HollowKnightActorCritic

FSM = ("Idle", "Evade Antic", "Dash Antic", "Attack Antic", "Recover")
observation_config = ObservationConfig(boss_fsm_vocab=FSM)
config = ModelConfig(observation=observation_config)
model = HollowKnightActorCritic(config)
model.eval()

spec = make_spec(observation_config)
obs = {
    key: torch.as_tensor(np.stack([value] * 2))     # a batch of two frames
    for key, value in spec.empty_observation().items()
}
# An all-zero boss row means "no boss"; give both frames a present boss in a known state.
for row in range(2):
    obs["boss"][row, spec.index("boss", "has_boss")] = 1.0
    obs["boss"][row, spec.slice("boss", "fsm_vocab_onehot")][FSM.index("Idle")] = 1.0

with torch.no_grad():
    action_logits, state_value, hidden = model(obs)
print(action_logits.shape, state_value.shape, hidden.shape)
# torch.Size([2, 9]) torch.Size([2, 1]) torch.Size([1, 2, 512])

# A small forward/backward pass, still no training loop: gradients reach every enabled
# encoder, the Fusion MLP, the shared GRU and both heads.
model.train()
action_logits, state_value, _hidden = model(obs)
loss = action_logits.pow(2).mean() + state_value.pow(2).mean()
loss.backward()
```

---

## 10. What is verified, and what is not

**Implemented and unit-tested offline** (the whole suite passes with torch installed; the
environment suite passes without it, since the model modules skip themselves):

* all four optional-encoder configurations, their Fusion widths, output shapes, finiteness,
  CPU execution and eval-mode determinism;
* the shared GRU: single-frame and sequence shapes, step-by-step equivalence, hidden-shape
  validation, the non-recurrent path, and gradients through the recurrent layer;
* encoder output shapes, categorical handling, masking, padding invariance and empty
  sequences;
* FSM index stability and every rejection path (missing, ambiguous, malformed, absent-boss);
* gradients through the encoders, Fusion and both heads;
* checkpoint round trip and every rejection path;
* the model running on observations the environment's own builder produced (mock mode).

**Not verified / open:**

* **The FSM vocabulary is a placeholder.** Until `ObservationConfig.boss_fsm_vocab` is
  enumerated for the boss under test, the model cannot run against a real boss. Nothing in
  this task invented that list.
* **No live-game observation has been fed to the model.** Compatibility is verified against
  the *contract* and against mock output, not against a live `rl_state.jsonl` capture.
* **No PPO, no policy distribution, no training loop here** — those are the separate
  `training/` package (see [`training.md`](training.md)), which turns the actor head's raw
  logits into a Bernoulli policy over the nine action slots, threads the hidden state
  through collection and evaluation, and trains on contiguous recurrent chunks.
* **The `length_normalizer` / `mp_normalizer` scales** are the environment's existing
  unverified knobs; the model consumes whatever the environment emits.
