# Atari Pong benchmark for the HK actor-critic

This package puts the Hollow Knight model's core into Atari Pong and asks one question:

> Can it reach a perfect 21-0 game within a 400,000-step budget?

A **step** is one policy decision. The ALE frameskip is 4, so 400,000 decisions is
1,600,000 Atari frames (about 27 minutes of emulated play).

### Result on this repository's 400k run

The final pixel checkpoint wins every evaluated game **21-1** (nine of ten) or **21-3**
(one of ten); the final 5-game evaluation is 21-1 in all five. A 100-game vectorised
evaluation won **100/100** games, every one exactly **21-1** — no 21-0 shutout, but one
point from it. See [`runs/pong/REPORT.md`](../runs/pong/REPORT.md) for the table, curves and
the two-phase PPO recipe that got there.

## What is reused, and what is swapped

The Hollow Knight observation is a structured contract (player, boss, threats, terrain)
and its action space is `MultiBinary(9)`. Pong has neither, so exactly two pieces differ;
everything else is the HK model:

| Component | Hollow Knight | Pong benchmark |
| --- | --- | --- |
| Front-end | Player + Boss + optional Entity/Terrain encoders | `pixels`: Nature-DQN CNN; `ram`: 128 -> 512 MLP |
| Fusion | `FusionMLP` 256 -> 512, dropout | same module and widths |
| Recurrence | shared `nn.GRU(512 -> 512)` | same width and depth |
| Actor | 512 -> 128 -> 9 Bernoulli logits | 512 -> 128 -> 6 categorical logits |
| Critic | 512 -> 128 -> 1 | same |
| Algorithm | clipped PPO, GAE, recurrent chunks | same objective and GAE |

The 9-slot Bernoulli head cannot represent Pong's mutually exclusive six actions, so the
Pong variant uses a categorical head. The structured encoders have no Pong counterpart, so
a CNN (or a RAM MLP) replaces them. The Fusion MLP, GRU and 128-wide heads are unchanged.

Two front-ends are supported:

* `pixels` — the standard Atari benchmark: 4-frame stack of 84x84 grayscale frames.
* `ram` — the structured 128-byte ALE RAM state. This is the closer analogue of the HK
  model's structured input and removes the vision-learning burden.

## Environment

```
ALE/Pong-v5
  pixels: AtariPreprocessing (no-op reset, frame skip 4 + max-pool, grayscale, 84x84)
          -> ClipReward(-1, 1) -> FrameStack(4)
  ram:    ALE obs_type=ram, frameskip 4 -> NoopReset -> ClipReward(-1, 1)
```

Pong ends when one side reaches 21 points, and ALE caps an episode at 108,000 emulated
frames (27,000 decisions at frameskip 4). The maximum episode return is +21; a perfect game
is 21-0. By default the evaluation policy is deterministic (argmax), and every evaluation
also records the point split.

## Run

```bash
# Standard pixel benchmark, 400k decisions.
python -m pong.train --obs-mode pixels --total-steps 400000 --run-name my-run

# Structured RAM state.
python -m pong.train --obs-mode ram --total-steps 400000 --run-name my-run-ram \
    --n-envs 8 --rollout-len 125

# Evaluate a checkpoint (deterministic by default).
python -m pong.train --eval-only runs/pong/my-run/best.pt --eval-episodes 5

# Many games quickly, across parallel environments.
python -m pong.vec_eval runs/pong/my-run/best.pt --episodes 100 --envs 10
```

Useful switches (defaults in `pong/config.py`):

| Flag | Meaning |
| --- | --- |
| `--n-envs`, `--rollout-len` | steps per update = `n_envs * rollout_len` |
| `--no-use-gru` | frame-local ablation; Fusion and heads unchanged |
| `--dropout` | Fusion dropout (default 0.1; the pilot runs use 0.0) |
| `--actor-gain` | final actor layer init gain (default 1.0, matching the HK model) |
| `--obs-norm frame` | standardise each pixel stack (important: Pong's background dominates a raw frame) |
| `--gamma`, `--gae-lambda` | credit-assignment horizon |
| `--epochs`, `--minibatch-envs` | gradient steps per rollout |
| `--lr`, `--ent-coef` | PPO optimisation |
| `--eval-interval`, `--eval-episodes` | evaluation cadence |
| `--sticky-actions` | ALE repeat-action probability (default 0.0) |

## Artifacts

Each run writes to `runs/pong/<run-name>/`:

| File | Contents |
| --- | --- |
| `config.json` | the complete frozen configuration |
| `metrics.jsonl` | one record per update and per evaluation |
| `eval_episodes.jsonl` | per-game returns, lengths, points scored/allowed, action counts |
| `events.out.tfevents*` | TensorBoard scalars |
| `latest.pt`, `best.pt`, `step_*.pt` | checkpoints (model, optimizer, config, step) |
| `training_curve.png` / `.svg` | training and evaluation curves |
| `summary.json` | the final answer, including whether a perfect game occurred |
| `perfect_game.gif` | recorded on request when an evaluation game is 21-0 |

## Interpreting a result

The benchmark reports:

* `train_perfect_games` — perfect games seen during stochastic rollouts;
* `eval_perfect_games` — perfect games in deterministic evaluation;
* `best_eval` and `final_eval` — mean/min/max return and point splits;
* `reach_perfect` — true if any of the above produced a 21-0 game.

A negative result is informative: PPO from pixels is sample-inefficient on Atari, and
400k decisions (1.6M frames) is well below the ~10M-step budget a standard Atari PPO run
uses. The `ram` mode isolates that from the model/PPO implementation.

## Tests

```bash
python -m pytest tests/test_pong.py -q
```

The tests cover pixel/RAM model shapes, recurrent reset semantics, GAE against a naive
loop, a PPO update, and both environment modes.
