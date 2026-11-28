# RL infrastructure layer

The pieces a training loop needs *around* an algorithm: the unit of experience, the replay
buffer, the reward manager, the loss boundary, checkpointing, metrics and update
scheduling. **No network, no policy, no loss formula and no optimiser live here** — the
actor-critic architecture is the separate `model/` package (see
[`model_architecture.md`](model_architecture.md)), and the algorithm itself is the separate
`training/` package (see [`training.md`](training.md)), which consumes all of this unchanged.
Everything in this document is validated offline, without a game.

```
hk_rl_env/rl/
  transition.py   Transition, Batch          -- the unit of experience
  replay.py       ReplayBuffer               -- fixed-capacity FIFO store, sampling
  sampler.py      TransitionCollector, collect_*  -- env -> transitions (multi-env)
  losses.py       LossModule, LossOutput     -- the loss interface (no algorithm)
  metrics.py      MetricsWriter, loggers     -- dependency-free metric logging
  checkpoint.py   CheckpointManager          -- atomic save/restore
  schedule.py     UpdateScheduler            -- the collect/train cadence
configs/reward.yaml                          -- the reference reward-weight set
configs/bosses/<boss>/reward.yaml            -- a boss folder's own weights (merged over it)
```

The reward manager is **not** reimplemented here: it is
`hk_rl_env.envs.reward.RewardManager` (the alias of `RewardCalculator`), re-exported by
`hk_rl_env.rl`, because reward is a property of the environment, not of the learner.

---

## 1. Transition

```python
@dataclass(frozen=True)
class Transition:
    obs: Mapping[str, np.ndarray]      # the structured observation the action was chosen from
    action: np.ndarray                 # length-9 MultiBinary vector (8 keys + noop)
    reward: float
    next_obs: Mapping[str, np.ndarray]
    terminated: bool
    truncated: bool
    env_id: str                        # which environment
    episode_id: int                    # which episode within it
    step_id: int                       # the step index within that episode
```

Built with `Transition.from_step(...)`, which **copies** both observations so a stored
transition never aliases arrays the environment reuses. `done` is `terminated or truncated`.

There is deliberately **no** `duration_s`, no rejected/timeout/cancelled counters and no
termination-reason field — the brief excludes them. `Batch.from_transitions(rows)` stacks a
sequence of transitions into `(B, ...)` arrays, preserving `env_id`, `episode_id` and
`step_id` as arrays so a mixed-environment batch stays traceable.

## 2. Replay buffer

`ReplayBuffer(capacity, seed=...)`:

| operation | behaviour |
|---|---|
| `add` / `extend` | one / many transitions; overwrites the oldest when full (FIFO) |
| `sample(n, rng=...)` | `n` transitions at random, **without replacement** |
| `sample_sequences(len, n)` | `n` contiguous runs of `len`, never crossing an episode or env boundary |
| `__len__`, `full`, `clear()` | length, fullness, empty it (capacity kept) |
| `episode_ids()` | `{env_id: [episode ids]}` present in the buffer |
| `save(path)` / `load(path)` | whole buffer state to an `.npz`, atomically |
| `state_dict()` | the numpy contents in logical order (for a combined checkpoint) |

Multi-environment rows are stored together with their `env_id`/`episode_id`/`step_id`
intact. **Episode-boundary correctness**: `sample_sequences` only starts a run where every
transition shares one `env_id` and `episode_id` and `step_id` increases by one each step, so
a sequence can never stitch two episodes together or bridge a gap. There is no trajectory
*store* — sequences are a boundary-respecting view over the ring, not persisted episodes.

## 3. Reward manager

`RewardManager` (= `RewardCalculator`). Every term is computed independently, weighted
independently, and reported **raw, weighted and as a total** so it can be logged and tuned
in isolation:

```python
breakdown = env.reward_calculator  # or RewardManager(RewardConfig(...))
b = breakdown.compute(current_state, previous=prev_state,
                      action_buttons=..., fresh_observation=True, action_failed=False)
b.damage_dealt, b.whiffed_attack, ...     # weighted terms (sum == b.total)
b.raw["damage_dealt"]                     # the raw quantity behind each term
b.as_record(prefix="reward/")             # flat {raw, weighted, total} for a logger
```

| term | raw quantity | sign | default weight |
|---|---|---|---|
| `damage_dealt` | Σ boss HP removed | + | `1.0` / normalizer `32` |
| `damage_taken` | player masks lost (`player.hp` delta) | − | `0.0` (recommended `5.0` in `configs/reward.yaml`; `hornet_boss_1` runs `0.5` / normalizer `2` in its own `reward.yaml`) |
| `boss_defeat` | # buckets whose last HP ≤ 0 then left `bosses[]` (or, with `boss_defeat_on_removal`, a member that left a non-empty group) | + | `0.0` |
| `distance_shaping` | `prev_dist − cur_dist` (potential-based) | +/− | `0.1` / normalizer `50` |
| `distance_band` | `Φ(cur) − Φ(prev)`, `Φ(d) = −max(0, |d−pref|−tol)` | +/− | `0.0` |
| `whiffed_attack` | # attack runs that landed no damage | − | `0.0` |
| `whiffed_spell` | # soul-spending casts that landed no damage | − | `0.0` |
| `step_penalty` | 1 per step | − | `0.0` |
| `state_timeout_penalty` | 1 when no fresh frame | − | `0.0` |
| `action_failure_penalty` | 1 when the transport failed | − | `0.0` |
| `action_penalty` | 1 when the action changes and is attack-like | − | `0.0` |

Design points demanded by the brief, and how they are met:

* **Damage events vs distance.** Damage dealt comes only from a real boss-HP delta; distance
  terms come only from geometry. They are separate terms and never double-count.
* **Whiffs are event-based, never a single-frame guess.** An attack run (`player.is_attacking`
  staying true, or a non-`none` `nail_art_type` staying the same) or a spell cast (soul spent,
  i.e. `player.mp` *decreased*) starts a pending whiff; it is charged only if **no boss-damage
  event follows within `whiff_window_steps` steps**. A hit in the window satisfies it, and a
  run of consecutive attacking frames counts as **one** attack (the run, not each frame).
* **Step-penalty frequency.** Charged once per `step()` call, independent of `dt` and of how
  long the action is held, so a policy cannot game it by varying action duration.
* **Missing/invalid boss state.** Absent HP means "no measurement"; no term fabricates a
  value and the total is always finite (no `NaN`).

### Where the weights come from

All weights live in `hk_rl_env.config.RewardConfig`. A training run launched with `--boss`
reads `configs/bosses/<boss>/reward.yaml`, which the loader merges into `shared.reward`
([`docs/boss_configs.md`](boss_configs.md) §3b). `configs/reward.yaml` is the same format as a
standalone reference set, which you can load and hand to the environment — **no code changes**:

```python
from hk_rl_env.config import load_reward_config
env = HollowKnightEnv(EnvConfig(..., reward=load_reward_config("configs/reward.yaml")))
```

`load_reward_config` rejects unknown keys, so a typo is a loud error, not a silently-ignored
weight — and so does the boss-folder loader. Print the effective values with
`python -m hk_rl_env.cli describe-reward --config configs/reward.yaml`, or check what a boss
folder resolves to with `python -m training.cli describe-config --boss <name>`.

### Verified vs pending live verification

* `damage_dealt`, `boss_defeat`, `distance_shaping`, `distance_band`, `step_penalty`,
  `state_timeout_penalty`, `action_failure_penalty`, `action_penalty`: **implemented and
  unit-tested offline**, over mock and synthetic data.
* `whiffed_attack` / `whiffed_spell`: **implemented and unit-tested offline** using the
  producer's `is_attacking` / `nail_art_type` / `mp` fields. Their *semantics* (a run of
  frames = one attack; a spell costs soul) match the live producer output observed in
  `rl_state.jsonl`. **Real in-fight behaviour is not yet verified against a live boss** —
  see §6.
* `damage_taken`: computed from the real `player.hp` field the producer now emits, so the
  input is verified; the *balance* of the penalty is a tuning choice, not a measurement.

## 4. Loss interface

```python
class LossModule(Protocol):
    def compute(self, batch: Batch, *, context: Mapping[str, Any] | None = None) -> LossOutput: ...

@dataclass
class LossOutput:
    total: float
    terms: Mapping[str, float]     # per-term losses
    metrics: Mapping[str, float]   # entropies, ratios, EV...  (not part of the total)
```

`LossModule` is a **protocol** (structural): a module only has to expose `compute`, so a
concrete implementation is free to subclass whatever it likes. `combine_terms(terms, weights)`,
`WeightedSumLoss` and `FunctionLoss` are generic *combinators* — they sum whatever terms a
caller provides with whatever weights a caller chooses and encode no learning rule. **No
concrete loss is implemented**: that is the algorithm phase.

## 5. Training infrastructure

* **Checkpoints** — `save_checkpoint(path, step=..., arrays={...}, meta={...})` and
  `load_checkpoint(path)`, plus `CheckpointManager(dir, keep_last=...)` for numbered files
  and `load_latest()`. Writes are atomic (temp file + `os.replace`), records a format
  version and a metadata SHA-256, and stores **arrays, not pickled objects**. A replay
  buffer's `state_dict()` drops straight in.
* **Metrics** — `MetricsWriter` is a protocol (a TensorBoard `SummaryWriter` fits the same
  shape). Ships with `JsonlMetricsLogger` (crash-safe JSONL) and `InMemoryMetricsLogger`.
  `flatten_mapping` flattens nested dicts; `mean_breakdowns` averages reward breakdowns into
  per-term means; `RewardBreakdown.as_record`/`LossOutput.as_record` produce the flat
  `{raw, weighted, total}` rows a scalar logger wants. There is **no TensorBoard writer**
  here on purpose: adding one would pull in a training stack this phase excludes.
* **Update schedule** — `UpdateScheduler(UpdateSchedule(min_transitions, update_every_steps,
  batch_size))` answers `should_update(...)` / `updates_due(...)` and is checkpointable.

## 6. Multi-environment sampling

`TransitionCollector(env)` drives one environment and stamps every transition with its
`env_id`, a running `episode_id` and a `step_id`; it is the **only** place that decides where
an episode ends, and it does so on the environment's own `terminated`/`truncated` signal —
never by guessing at the data. `collect_transitions(envs, buffer, steps=...)` runs them
sequentially; `collect_parallel(envs, steps=...)` runs each on its own thread with its own
collector. Isolation is structural (each worker owns its environment), and merging the
results into one buffer keeps every row's identity.

## 7. Offline demo

```bash
python -m hk_rl_env.cli describe-reward --config configs/reward.yaml
python -m hk_rl_env.cli rollout --config configs/mock_single.yaml --steps 20
python -m hk_rl_env.cli rollout --config configs/mock_multi_instance.yaml --steps 10
```

## 8. Pending live verification

Consistent with the rest of this project, the *mechanics* are unit-tested offline; the
following need one live session to confirm against the real game (and none of them block the
offline work):

1. **Whiff semantics in a real fight** — that a real nail swing / nail art shows up as a run
   of `is_attacking`/`nail_art_type` frames and a real cast drops `mp`, exactly as the
   sampling shows, and that the damage correlation holds at the producer's own rate.
2. **Reward balance** — the weights in `configs/reward.yaml` are a starting point, not a
   calibrated set; they require training runs (a later phase) to tune. The same applies to
   each boss folder's `reward.yaml`.
