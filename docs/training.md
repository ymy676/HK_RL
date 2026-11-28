# PPO training

The training pipeline: rollout collection, GAE, the PPO update, evaluation, metrics and
checkpoints. It consumes the environment (`hk_rl_env/`), the RL infrastructure it already
ships (`hk_rl_env/rl/`) and the actor-critic network (`model/`), including the network's
optional shared GRU (see §5a). Everything here is validated offline against mock
environments; **no game was launched**, and nothing below claims otherwise.

```
training/
  config.py       TrainingConfig (PPOConfig + SamplingConfig + EvalConfig), YAML loading
  tensors.py      numpy observation -> torch batch, masks kept integral
  policy.py       BernoulliPolicy: one Bernoulli per action slot, caller-owned hidden state
  rollout.py      RolloutBuffer, compute_gae, i.i.d. and sequence minibatches
  collector.py    RolloutCollector: the global target, acceptance rules, forced resets
  ppo.py          PPOLoss + PPOUpdater: epochs, minibatches, clipping, grad clip, KL
  evaluate.py     EvalRunner / ContinuousEvalRunner: the deterministic policy on eval instances
  checkpoint.py   the training checkpoint: model + optimiser + counters + RNG, atomic
  monitoring.py   metrics sinks (the existing writer + an optional SummaryWriter adapter)
  trainer.py      PPOTrainer: the loop, metrics assembly, checkpointing
  cli.py          `python -m training.cli ...`
```

## Why it is a separate package

`hk_rl_env/` is framework-free — nothing under it imports torch, and `pyproject.toml` says so.
The algorithm needs PyTorch, so it lives outside, as a sibling of `model/`. `Transition` gains
no field either: the policy quantities a rollout needs (`log_prob`, `value`, the policy
version) live on the rollout, not on the unit of experience, whose documented contract
excludes them.

---

## 1. The loop

```
for rollout_index in range(total_rollouts):
    collector.begin_rollout()   # re-arm instances left mid-episode by the last boundary
    measures = collector.collect()          # one fixed policy version throughout
    V(next_obs) for truncated rows          # and nothing else
    gae = rollout.compute_gae(...)
    update = ppo.update(rollout)            # n_epochs of minibatches
    policy.publish()                        # the weights changed, so the version does
    metrics |= eval if due |= checkpoint if due
    rollout.clear()
```

Weights move **only** between rollouts. Collection is synchronous by design: every transition
in a rollout was produced by exactly the policy version that rollout records, and the
collector *checks* that rather than assuming it. An asynchronous variant is out of scope.

**Live games are frozen for the update.** Between `collect()` and the next rollout the training
processes are suspended (`training.freeze_during_update`, on by default when
`training.freeze_registry` names the launcher's `instances.json`), so physics, boss timers and
the state producer stop for the PPO window instead of letting the fight advance under the old
policy. Only training instances are suspended: evaluation instances are never frozen -- a
continuous eval window keeps fighting through the update, and a pass-based eval runs inside
that same window. The next rollout resumes the training processes before its first reset. A process that
has already exited is skipped, and an exception in the update still resumes through a
`finally` — only a killed Python process can leave a game suspended.

## 2. Collection: a global transition budget

One rollout is **a global number of valid transitions**, not an episode and not a fixed number
of steps per environment. This is the part of the brief the rest of it hangs off:

* every healthy training instance contributes to one shared `RolloutBuffer`, in whatever
  amounts it manages;
* once the *global* accepted count reaches `target_transitions`, dispatch stops;
* in-flight actions finish, and **whatever they add is kept** — overshoot is never discarded;
* nothing waits for a fight to end, so a long fight cannot hold an update up.

### What counts as a transition

Only a completed, valid transition. `TransitionCollector` (the existing one) does the
episode/step stamping and the genuine-terminal auto-reset; the classification is the
collector's:

| case | how it is recognised | effect |
|---|---|---|
| duplicate | the same `(env_id, episode_id, step_id)` was already accepted | rejected — a retried message can never become a second row |
| stale | `info['observation_is_new'] is False` | rejected: the state did not advance, so this is not a state transition (`sampling.drop_stale_transitions`, on by default) |
| rejected / cancelled / timed out / errored command | `info['action']` | **counted** always; dropped only when `sampling.drop_failed_actions` is set (off by default) |
| completed | otherwise | accepted |

Note the asymmetry, which is deliberate: an acknowledgement is not a transition, and neither is
a repeated state update — but a step whose command the game refused *did* advance the state and
*was* scored by the reward manager (which already charges `action_failure_penalty`), so it is
kept unless you ask otherwise.

### The sampling boundary is not a terminal

When the budget is reached, an instance left mid-episode is **forcibly reset** rather than
preserved across updates. Its unfinished transition keeps no bootstrap, its final observation
is discarded, and the environment is re-armed before the next rollout.

`begin_rollout()` only *marks* that reset (`pending_reset`); each instance performs it in its
own collection thread, before its first step. That is deliberate: a live re-arm is a blocking
scene load, and doing the restarts one after another on the caller's thread left the first
instance sitting in its new fight, with no action dispatched, until the last instance had
loaded — several seconds of a motionless knight on every rollout. A reset that fails disables
that instance like any other per-instance failure; it does not abort the run.

An instance the environment already re-armed after a **genuine** terminal is *not* reset a
second time — in live mode that would mean a second fight restart. The collector tracks
`reset_needed` for exactly this reason, and a genuine terminal keeps its true termination
semantics throughout.

### Instance health

Every instance is driven independently, and its failures are contained: an exception, an
observation the model refuses, or exceeding the collection deadline disables **that** instance
while the others carry on. If none is left, the rollout raises and names every instance's
failure instead of spinning. Loop bounds that make a spin impossible even when an instance
produces nothing acceptable: `collection_timeout_s` and `max_steps_per_instance`.

`max_workers` above 1 drives instances on their own threads; `1` runs them sequentially, which
is fully deterministic and is what the offline tests use.

Because a thread cannot be killed, one that is still inside its environment at the deadline
is disabled rather than reused (a second thread on the same environment would be a data
race). It first gets a short grace — `THREAD_ABANDON_GRACE_S`, 5 s — to leave its current
step, which is how long a step can legitimately take. Keep `collection_timeout_s`
comfortably above a normal rollout's duration: a deadline that sits on the rollout's own
duration expires with every worker mid-step, and without the grace that disabled the whole
run.

## 3. GAE and episode boundaries

```
delta_t     = reward_t + gamma * next_value_t * (1 - terminated_t) - value_t
advantage_t = delta_t + gamma * gae_lambda * continuation_t * advantage_(t+1)
return_t    = advantage_t + value_t
```

Rows are appended in production order across interleaved environments, so the walk runs per
`env_id` group in reverse time order. `continuation_t` is derived, not stored:

| case | `continuation` | `next_value` |
|---|---|---|
| genuine `terminated` | 0 | — |
| `truncated` (step limit, state timeout, replay EOF) | 1 | `V(next_obs_t)` |
| the env's **last** row of the rollout, not `done` (**forced sampling boundary**) | 0 | — |
| anything else | 1 | `value_{t+1}`, same episode (checked) |

Three consequences worth stating plainly:

* **A genuine terminal never bootstraps**, whatever the configuration.
* **The discarded final observation is never read.** The only rows that would need a
  `next_obs` are the truncated ones, and a forcibly cut row is not truncated — it is simply the
  last of its group. `RolloutBuffer.rows_needing_bootstrap()` returns exactly the truncated
  rows, so the discarded observation is not required to exist at all.
* **Truncation does bootstrap** (the standard PPO treatment, and configurable via
  `ppo.bootstrap_on_truncation`), from the transition's *own* next observation. A truncated
  row that has no bootstrap value raises rather than silently bootstrapping from zero.

A non-terminal row followed by a different episode id is a structural error and raises: an
advantage must never be built across an episode boundary by accident.

Advantages are standardised once per rollout, with an epsilon guard and a refusal to divide by
a non-finite or zero variance. Any non-finite advantage, return, log-probability, loss or
gradient raises.

## 4. Policy versioning

`BernoulliPolicy.policy_version` is bumped by `publish()`, which the trainer calls only after a
successful PPO update. The collector records it when a rollout begins and **stops the rollout**
if it changes mid-flight, so "one rollout, one policy version" is a checked invariant. The
version is part of every checkpoint, so a resumed run does not re-issue version numbers.

## 5. The PPO update

```
ratio        = exp(new_log_prob - old_log_prob)
policy_loss  = -mean(min(ratio * advantage, clip(ratio, 1-eps, 1+eps) * advantage))
value_loss   = 0.5 * mean((value - return)^2)     # value clipping only if clip_range_vf is set
loss         = policy_loss + value_coefficient * value_loss - entropy_coefficient * entropy
```

`new_log_prob` and `entropy` come from the model's own nine logits (logits are clamped
symmetrically first, so a saturated actor cannot yield an infinite log-probability);
`old_log_prob` was stored when the action was taken, under `eval()` mode, so it is a
deterministic function of the weights that produced it. The update runs in `train()` mode, the
usual PPO arrangement.

Per minibatch: the loss is checked finite, the gradients are clipped with `max_grad_norm` and
their norm logged, every parameter's gradient is checked finite **before** the step, and the
approximate KL (the non-negative k3 estimator) is monitored. With `early_stop_on_kl`, the epoch
loop breaks as soon as a minibatch's KL exceeds `target_kl`.

`UpdateStats` also produces a `hk_rl_env.rl.losses.LossOutput`, so `as_record("ppo/")` and the
project's existing metrics path work unchanged. (The project's `LossModule` protocol reports a
`float` total, so it is a *reporting* boundary rather than a differentiable one; the tensors
needed for backprop are this module's own.)

## 5a. Recurrent PPO (the shared GRU)

The actor-critic has a shared GRU by default (`training.model.use_gru: true`). A recurrent
policy is not i.i.d., so the rollout and the update carry its state explicitly:

**Collection.** `BernoulliPolicy.act(..., hidden=...)` returns a `PolicyStep` with both the
state it ran from (`hidden_in`) and the state it produced (`hidden_out`). Each training
worker owns its own `hidden`; the policy stays stateless, so instances on separate threads
never share mutable state. A worker starts a fresh zero state on:

* the first step of a rollout (`begin_rollout` clears it),
* a genuine terminal (`TransitionCollector.current_episode_id` changes when its auto-reset
  fires),
* the forced sampling boundary (`_boundary_reset`, which produces no `done` transition).

A dropped/stale step still advances the worker's hidden state — the policy did run on that
observation — but only accepted rows store it in the `RolloutBuffer`.

**The update.** `RolloutBuffer.sequence_minibatches` replaces the i.i.d. permutation:

1. accepted rows are grouped by `(env_id, episode_id)` in production order;
2. each group is cut into contiguous chunks of at most `ppo.sequence_length` decisions;
   a chunk also ends at a `step_id` discontinuity, because a dropped step makes the
   accepted rows non-adjacent and replaying across the gap would not reproduce the state
   collection used;
3. each chunk is initialized from its first row's stored `hidden_in` (so early epochs are
   exact and later epochs keep the standard stored-state approximation at chunk starts);
4. chunks are shuffled per epoch, packed greedily into minibatches, and right-padded with
   zeros; a `sequence_mask` marks the real timesteps.

`ppo.minibatch_size` is a **transition budget**, not a hard cap: a single chunk longer than
it becomes a one-chunk minibatch. All loss terms (policy, value, entropy, KL, clip fraction,
mean ratio) are reduced with that mask, so padding cannot dilute them.

**Bootstrap.** For a genuinely truncated row, `V(next_obs_t)` is computed from that row's
stored `hidden_out` — the state that follows it — never from a fresh zero state.

**Evaluation** carries one hidden state per eval environment and resets it on every
`env.reset()` (pass start, and after each `done`). A continuous runner's mid-fight weights
refresh leaves the current hidden state in place; the shown policy was already approximate
between updates.

Set `training.model.use_gru: false` to recover the original frame-local model: no hidden
state is stored, and the update uses the i.i.d. `minibatches()` path unchanged.

Checkpoint format is now **version 3** (version 2 added the recurrent configuration; version 3
widened the PPO-facing vector to 512 and added the player `charge_norm` column). GRU weights
are ordinary `state_dict` entries, so
they round-trip; hidden states are not checkpointed, and a resumed run starts each rollout
from zero.

---

## 6. Evaluation

Configured with `eval.enabled` plus at least one instance carrying the `eval` role (the live
launcher supplies both). Eval instances use the deterministic (argmax) policy by default and
never contribute a transition to the training rollout. Two shapes share that role:

* **Continuous** (`eval.continuous: true`, written by the launcher for a rendered window) — one
  fight after another from a dedicated thread per instance, reset on exactly the terminal
  conditions a training instance uses (player damage, death, the step budget). It is
  independent of the update: training never resets or pauses it, and the eval process is not
  suspended during the PPO update. It scores against a private copy of the policy, refreshed
  after every published update, so the window never races the update and shows the last
  published weights. `eval.interval_updates` controls how often its counters are logged, not
  when it fights; each snapshot reports the fights since the previous one.
* **Pass-based** (the default elsewhere) — a bounded pass of `eval.steps` decisions every
  `eval.interval_updates` updates, inside the update window, reset at pass start and after each
  episode. When a pass stops driving an instance, its held buttons are released so a watched
  instance does not keep moving between passes.

A checkpoint can also be evaluated **without training**: `scripts/live_eval.py --run <run>
--checkpoint <ckpt>` rebuilds the model from the checkpoint's own configuration, checks the
selected instances against its observation contract, and drives them with
`ContinuousEvalRunner`. It never writes a rollout, never freezes a game, and with a GRU starts
every fight from a fresh hidden state. `--config <yaml>` skips the live readiness check for an
offline/mock run; `--instance ID` selects an instance explicitly.

Two quantities are recorded, both taken from what the environment already exposes:

* **`eval/boss_hp_decrease`** — total boss HP removed, from `raw['damage_dealt']` in the
  environment's own reward breakdown. The dense signal, which matters because a boss defeat is
  rare early on. This is the default `best` metric.
* **`eval/boss_defeated`** — eval episodes that ended with a boss whose last HP reached zero
  then left `bosses[]` (`defeated_bosses`), or — when `reward.boss_defeat_on_removal` is on
  — a member that left a still-non-empty group (the Godhome Mantis Lords' clones are
  destroyed at a non-zero HP floor).

A `best` checkpoint is written only when `eval.save_best` is set *and* an eval instance exists.
Training episode reward is deliberately never the criterion. Instances with the `debug` role are
validated and reported but not driven at all.

The live launcher assigns the `eval` role to the rendered window first, and does so by default
when it launches two or more processes (`--eval-instances`). That makes the fight you can watch
the deterministic evaluation fight, while the headless processes produce the training data. A
single process cannot be both, so `--instances 1` leaves the window training with evaluation
off; pass `--eval-instances 0` to opt the window back into training.

## 7. Checkpoints and resume

One atomic file (temp file + `os.replace`) through the project's existing container, holding:
the whole model `state_dict`, the optimiser state (decomposed into arrays and scalars, rebuilt
through PyTorch's own `load_state_dict`), the rollout index, policy version, applied-update and
total-transition counters, the training configuration, the instance summary, and the numpy and
torch RNG states.

Loading verifies the architecture fingerprint, the model config, the action count, the FSM
vocabulary fingerprint and the observation-schema fingerprint **before** it touches a weight,
then loads with `strict=True`. A mismatch is refused with a message naming the difference — a
checkpoint from a model with different encoder switches, a different entity pooling mode,
a different FSM vocabulary or a different observation contract never partially fills a model.

```bash
python -m training.cli train --config configs/train_mock.yaml --resume runs/mock/checkpoints/ckpt_00000012.npz --rollouts 20
```

`--rollouts` sets the total for the run (not the number to add), so resuming from rollout 12
with `--rollouts 20` runs the remaining 8.

## 8. Configuration

All of it in one place — a `training:` block in the same YAML file that describes the
environments, so the two cannot drift apart. `configs/train_mock.yaml` is the worked example.
Unknown keys are rejected at any depth.

A run can also be loaded from a **boss folder** with `--boss NAME` instead of `--config PATH`:
`configs/bosses/<name>/config.yaml` carries the same `training:` block, and the generated
`vocabulary.yaml` beside it supplies the observation vocabularies. The two flags are mutually
exclusive. See [`boss_configs.md`](boss_configs.md).

Live Godhome templates set `device: cuda` with `sampling.batch_inference: true`: rollout
collection is inference-bound, and one batcher thread feeds every ready worker through a single
CUDA forward (the metrics appear under `sampling/inference/`). The continuous eval runner's
private copy runs on the CPU (`eval.device: cpu`) so the monitoring window does not open a second
CUDA stream. `scripts/live_eval.py --device cpu` overrides the device for inference-only CPU
runs; `torch_threads` is the equivalent CPU-fallback knob.

```yaml
training:
  seed: 0
  device: auto                  # auto | cpu | cuda  (cuda is refused, not downgraded)
  total_rollouts: 20
  checkpoint_dir: runs/mock/checkpoints
  checkpoint_interval: 10
  keep_last_checkpoints: 5
  log_interval: 1
  metrics_path: runs/mock/metrics.jsonl

  model:                        # the network's own knobs, per boss
    use_entity_encoder: true    # one switch for both threats and telegraphs
    use_terrain_encoder: true   # independent of the above
    use_gru: true               # shared GRU after Fusion; false = frame-local baseline
    gru_layers: 1
    gru_dropout: 0.0            # only meaningful with gru_layers > 1
    entity_pooling: attention   # attention (default) | mlp; how threats/telegraphs pool
    attention_heads: 4          # only used by the attention pooler
    dropout: 0.1
    # Layer widths are NOT settable: they are the mandated architecture and are rejected
    # if changed (including gru_hidden_dim, fixed at 512).  Neither is `observation` --
    # the contract is the instances' own.

  sampling:
    target_transitions: 512     # the GLOBAL accepted-transition target
    max_workers: 2              # null = one per instance; 1 = sequential and deterministic
    collection_timeout_s: 120.0
    max_steps_per_instance: 5000
    drop_stale_transitions: true
    drop_failed_actions: false
    batch_inference: true       # one batcher thread for all ready workers (live)
    inference_gather_ms: 2.0    # short window to accumulate a batch
    inference_timeout_s: 10.0   # a worker gives up if the server does not answer

  ppo:
    learning_rate: 3.0e-4
    gamma: 0.99
    gae_lambda: 0.95
    clip_range: 0.2
    clip_range_vf: null         # value clipping off unless set
    value_coefficient: 0.5
    entropy_coefficient: 0.01
    max_grad_norm: 0.5
    n_epochs: 4
    minibatch_size: 128
    sequence_length: 32         # decisions per recurrent chunk; ignored without a GRU
    target_kl: 0.015
    early_stop_on_kl: true
    normalize_advantages: true
    bootstrap_on_truncation: true
    logit_clamp: 20.0

  instance_roles:               # train | eval | debug; unlisted means train
    hollow_knight_0: train
    hollow_knight_1: train
    eval_0: eval

  eval:
    enabled: true
    device: cpu                 # continuous eval copy off the training GPU
    interval_updates: 10
    steps: 60
    deterministic: true
    best_metric: eval/boss_hp_decrease
    save_best: true

instances:                      # the environment's own block, unchanged
  - instance_id: hollow_knight_0
    mode: mock
    options:
      mock: {fsm_cycle: ["Idle"]}
```

`load_training_config(path)` returns `(InstanceConfig, TrainingConfig)`: the instance half is
built by the environment's own `load_configs`, and the two are then checked against each
other. Startup rejects, before anything is built: an unknown instance id or role, no training
instance at all, `eval.enabled` with no eval instance, `save_best` without evaluation, a
minibatch larger than the rollout target, a bad `device`, any out-of-range hyper-parameter,
and a model architecture off the mandated specification. `--rollouts` and `--checkpoint-dir`
override the file; `describe-config` prints the effective values, every instance's role, and
the resolved architecture (enabled encoders, fusion input width, the FSM vocabulary in use).

## 9. Launching it

```bash
# the whole thing, offline, over two mock instances plus an eval instance
python -m training.cli describe-config --config configs/train_mock.yaml
python -m training.cli train --config configs/train_mock.yaml

# a short smoke run
python -m training.cli train --config configs/train_mock.yaml --rollouts 3

# resume
python -m training.cli train --config configs/train_mock.yaml \
    --rollouts 20 --resume runs/mock/checkpoints/ckpt_00000012.npz
```

`python -m training.cli` needs PyTorch; the environment and the mock instances do not.

For a **live** run, point the `instances:` block at one instance's state file under the
run's `state/` directory (`scripts/live_launch.py` generates this: `state_source_path` is
`<run>/state/rl_state_<instance>.jsonl`) and at the receiver's socket, add the `training:`
block, and
enumerate the boss's FSM states (see the blocker below). Nothing in `training/` launches the
game: it drives whatever environments the configuration names, through the same action channel
the rest of the project uses.

## 10. Metrics

Logged through the project's existing `MetricsWriter` boundary — a JSONL file, memory, and/or
TensorBoard. `training.tensorboard_dir` enables a TensorBoard sink; it is the only place
TensorBoard is imported, so a run without that setting needs no TensorBoard install. With it
set, `python -m tensorboard.main --logdir <dir>` (or `tensorboard --logdir <dir>`) serves the
scalars. One record per rollout:

* **`sampling/`** — rollout index, policy version, target vs accepted transitions, overshoot,
  samples taken, attempts, duration, transitions/second, healthy instances, and the completed /
  duplicate / stale / rejected / cancelled / timed-out / failed / discarded / forced-reset
  counters, plus per-instance accepted counts and health.
* **`episode/`** — finished episodes, mean return, mean decisions, mean **game frames**, boss
  defeats (the wins count), **`win_rate`** (wins / finished attempts; a truncated attempt counts as a
  non-win), **`boss_hp_decrease`** and **`mean_boss_hp_decrease`** (boss HP points removed per
  fight, from the environment's own `raw['damage_dealt']` — the same quantity evaluation
  uses), player deaths, every termination and truncation reason, and the mean length and
  return of the episodes the boundary cut.
* **`fight/`** — per fight, stepped by the run's fight ordinal rather than the rollout index:
  `fight/win` (0/1), `fight/boss_hp_decrease` and `fight/decisions`. Per rollout,
  `fight/finished_total`, `fight/wins_total`, `fight/win_rate_running` and
  `fight/mean_boss_hp_decrease_running` carry the whole-session line. The counters are stored
  in each checkpoint, so a resumed run continues the same series.
* **`reward/`** — the mean of every component the environment itself reports, weighted and raw.
  Nothing is invented here.
* **`gae/`** — rows, groups, terminated / truncated / continued / boundary / bootstrapped row
  counts, and the raw advantage mean and standard deviation.
* **`ppo/`** — policy loss, value loss, entropy, approximate KL, clip fraction, mean ratio,
  gradient norm, learning rate, explained variance, epochs completed, minibatches, whether the
  epoch loop stopped early, duration, and GPU memory on CUDA.
* **`eval/`** — the evaluation block above, on the interval.

## 11. What is reused, and what is not

| reused | how |
|---|---|
| `HollowKnightEnv` | the only environment; no wrapper, no replacement |
| `Transition` | the unit of experience, **unchanged** — no field added |
| `TransitionCollector` | episode/step stamping and the genuine-terminal auto-reset. Two read-only accessors were added to it (`current_observation`, `last_info`), because the policy needs the state its action is chosen from and the collector previously dropped `info` |
| `stack_observations` | the batching convention, via `training.tensors` |
| reward manager | every logged reward term comes from `info['reward']` |
| `MetricsWriter`, `flatten_mapping`, `LossOutput` | the logging and loss-reporting boundaries |
| `save_checkpoint` | the atomic container the training checkpoint is written through |
| `architecture_fingerprint`, `observation_schema_record` | checkpoint compatibility verification |
| `HollowKnightActorCritic` | read only for its logits and its value; the architecture is untouched |

| deliberately **not** used | why |
|---|---|
| `ReplayBuffer` | it is an off-policy *replay store* (capacity, FIFO overwrite, random sampling, save/restore). A PPO rollout is single-pass, fixed-policy and cleared after one update; forcing it through would mean reinterpreting `capacity` as a rollout size. It is left intact for a future off-policy phase |
| `UpdateScheduler` | its cadence is "how many environment steps since the last update"; the sampling rule here is a global transition target, which is a different question. It is untouched |
| a trajectory store | not added: `RolloutBuffer` is transient and per-iteration. The brief forbids one, and the project already keeps episodes out of first-class objects |

## 12. Two interface gaps fixed, and one latent bug

1. **The mock could not feed the model.** `MockStateSource` emits no FSM every fourth frame —
   a fixture for the model's *rejection* path, which the model tests assert. A present boss with
   no FSM slot lit makes the model raise `FSMValidationError` by design, so the model could not
   consume a single mock frame and a mock-mode rollout was impossible.
   `MockOptions.fsm_cycle` makes the cycle configurable; the **default is byte-identical**, so
   all 610 pre-existing tests still pass. A training config sets a cycle with no `None`.
2. **`TransitionCollector` dropped `info`.** The collector needs `observation_is_new`, the
   action lifecycle and the episode verdict of the step that produced the transition it was
   just handed. Two read-only accessors were added; nothing else changed.
3. **`RewardCalculator.compute` crashed on a step with no observation at all**
   (`current is None` — the very first step of an episode whose reset produced no frame).
   It now returns the documented `first_step` breakdown (no term, total zero) instead of raising
   `AttributeError`. This is reachable in live mode: a reset that times out leaves no previous
   frame, and the reward is computed before the episode verdict.

## 13. Verified, and what still needs a live game

All 716 tests pass offline (`pytest tests -q`), 106 of them new. Verified by test:

* a synthetic rollout is collected and used for a PPO update with no game involved;
* GAE produces finite advantages and returns, against hand-computed values;
* a genuine terminal does not bootstrap; a non-terminal row followed by a new episode raises;
* a forced-reset boundary does not connect advantages, and its discarded final observation is
  never required to exist (a boundary row with **no** `next_obs` still computes);
* truncation bootstraps from its own next observation, and raises when that value is missing;
* a stale step, a rejected command and a duplicate step identity are counted and refused;
* collection stops at the global target, and overshoot from in-flight actions is kept;
* the policy version cannot change mid-rollout;
* the optimiser changes the parameters, and a non-finite loss is refused;
* checkpoint save → load restores weights, optimiser state, counters, policy version and RNG;
* a checkpoint from a different model is rejected, naming the difference;
* a stalled instance neither freezes the loop nor is silently counted;
* metrics are emitted for every rollout.

**Still needs a running Hollow Knight**, and is not claimed as verified here:

* the boss FSM vocabulary is still the shipped placeholder (`("none",)`). Training against a
  real boss raises `FSMValidationError`, which the collector reports as a per-instance failure
  naming the blocker. Enumerating the real states is a prerequisite for live training.
* the forced-reset policy is the deliberate first version: a fight in progress at the sampling
  boundary is abandoned and its final observation dropped, so the critic gets no bootstrap
  there. This biases the value function slightly; it is the documented choice, and the bootstrapped
  path exists for genuine truncations.
* everything the environment's own docs already list as unverified live — whiff semantics, the
  `hp` scales, reward balance — carries over unchanged, because the trainer only reads what the
  environment reports.
