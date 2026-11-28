# Hollow Knight RL

A Gymnasium environment, actor-critic model, and PPO training loop for boss fights in
Hollow Knight 1.5.78.11833.

The system is split across three repositories:

- HK_RL (this repository): state parsing, observations, rewards, environment, model, PPO
  training, and the live launch and evaluation scripts
- [HKRLEnvV2](https://github.com/ymy676/HKRLEnvV2): game mod that writes structured state as
  JSON Lines
- [HKRLReceiver](https://github.com/ymy676/HKRLReceiver): game mod that receives button states
  over TCP and applies them to the game

## Requirements

Python 3.10 or newer. `numpy` and `gymnasium` are required. `PyYAML` is needed for YAML
configurations. PyTorch is needed by `model/` and `training/`.

```bash
pip install -r requirements.txt
pip install -e .[training]
```

A pinned conda environment is also provided:

```bash
conda env create -f environment.yml
```

## Quick start without a game

```bash
python -m hk_rl_env.cli describe-observation
python -m hk_rl_env.cli run-mock --config configs/mock_single.yaml --steps 20
python -m training.cli train --config configs/train_mock.yaml --rollouts 1
```

Mock mode produces synthetic frames, so the environment, reward manager, model, PPO update,
and checkpointing all run without the game.

## Live training

1. Install both mods into the game.
2. Launch one or more game processes:

```bash
python scripts/live_launch.py --instances 2 --boss hornet_boss_1 --boss-scene GG_Hornet_1
```

3. Train against the run:

```bash
python scripts/live_train.py --rollouts 20
```

`live_launch.py` writes a run directory under `runs/live_auto/` with `instances.json`, a
per-process mod configuration, and `train.yaml`. You can also start the trainer directly:

```bash
python -m training.cli train --config runs/live_auto/run_<stamp>/train.yaml
```

By default one game window is rendered and the other instances run headless at 3x game
speed. Use `--render none` for a fully headless launch, `--render all` to show every process,
and `--time-scale 1` to run at normal speed.

To evaluate a checkpoint without training:

```bash
python scripts/live_eval.py --run runs/live_auto/run_<stamp> \
    --checkpoint runs/live_auto/run_<stamp>/checkpoints/ckpt_00000100.npz
```

## Boss configuration

Each boss has a folder under `configs/bosses/<boss>/`:

- `config.yaml`: scene, instance settings, model shape, and training hyperparameters
- `reward.yaml`: reward weights for that boss
- `vocabulary.yaml`: closed vocabularies for the boss's states, threats, and terrain

Enumerate the vocabularies from a real capture before training:

```bash
python scripts/extract_vocabularies.py --boss hornet_boss_1 --write
```

The model one-hots categorical fields against these closed lists and rejects a token outside
them. There is no unknown slot. A missing or incomplete vocabulary is a configuration error,
not a silent zero.

Scene names used by the fight reset are Unity scene names, not boss names. Print the
catalogued names with:

```bash
python scripts/list_bosses.py
```

## Observation

The observation is a `gymnasium.spaces.Dict` of fixed-shape `float32` arrays. Shapes do not
depend on how many entities are present.

| key | shape (default) | notes |
|---|---|---|
| `player` | `(24,)` | position, abilities, state, attack state, nail-art charge |
| `boss` | `(7,)` | primary boss |
| `bosses` + `boss_mask` | `(4, 7)` + `(4,)` | all live bosses |
| `threats` + `threat_mask` | `(16, 17)` + `(16,)` | active attacks |
| `telegraphs` + `telegraph_mask` | `(16, 17)` + `(16,)` | warnings before an attack |
| `terrain` + `terrain_mask` | `(24, 11)` + `(24,)` | solid boxes |

Masks use `1` for a real entity and `0` for padding. Padded rows are zero. Categorical
fields are one-hot encoded over a closed vocabulary. Health is not part of the observation
for the player or the boss; it is measured only by the reward.

Details: [docs/observation_contract.md](docs/observation_contract.md).

## Actions

The action space is `MultiBinary(9)`: `left`, `right`, `up`, `down`, `jump`, `dash`,
`attack`, `spell`, and `noop`. The `noop` bit masks the other eight; when it is set, nothing
is held.

Buttons are level-based. A command carries the full desired button state, and a `1` stays
held until a later command sends `0`. There are no durations and no automatic release.

Commands are newline-delimited JSON with request ids, acknowledgements, retries, and
per-instance routing. Details: [docs/action_protocol.md](docs/action_protocol.md).

## Episode boundary

With `reset.enabled` and a `reset.boss_scene`, `reset()` starts that named fight and waits
for the receiver to report it live. The arena is reloaded in place when the knight is already
standing in it. The next observation is only accepted once the game's frame counter has
advanced past the reset, so buffered frames from the old fight cannot leak into the new
episode.

```yaml
reset:
  enabled: true
  boss_scene: GG_Hornet_1
  level: 0
  first_reset: attach
  on_failure: raise
```

## Model

The model is a modular actor-critic:

```
player             -> PlayerEncoder  -> 128  ┐
boss               -> BossEncoder    -> 128  │
threats+telegraphs -> EntityEncoder  -> 128  ├-> FusionMLP -> optional GRU -> actor (9 logits)
terrain            -> TerrainEncoder ->  64  ┘                            -> critic (1 value)
```

Player and boss encoders are always present. The entity encoder (threats and telegraphs), the
terrain encoder, the shared GRU, and the multi-boss encoder can each be switched on or off
from the configuration. A disabled encoder is not constructed and its observation keys are
not required.

Checkpoints store the full model configuration and observation schema. Loading a checkpoint
into a model with different switches or vocabularies is refused instead of partially loaded.

Details: [docs/model_architecture.md](docs/model_architecture.md).

## Training

`training/` implements PPO over the environment:

- one policy version per rollout, with a global transition budget shared by all instances
- GAE, clipped objective, sequence minibatches for the GRU, and KL early stopping
- atomic checkpoints containing the model, optimiser, counters, policy version, and RNG state
- optional evaluation instances that run the deterministic policy and report boss HP removed
  and boss defeats
- optional TensorBoard logging

Details: [docs/training.md](docs/training.md).

## Repository layout

```
hk_rl_env/     environment, state parsing, observations, actions, reward, and RL utilities
model/         PyTorch actor-critic
training/      PPO, rollout collection, checkpoints, evaluation
pong/          Atari Pong benchmark used to validate the PPO implementation
configs/       example configurations and per-boss folders
docs/          observation, action, reward, model, training, and multi-instance documentation
scripts/       live launch/train/eval, vocabulary extraction, boss listing, maintenance
```

The unit test suite used during development is not included in this repository.

## Further documentation

- [Observation contract](docs/observation_contract.md)
- [Action protocol](docs/action_protocol.md)
- [Reward and episode lifecycle](docs/reward_and_episode.md)
- [RL infrastructure](docs/rl_infrastructure.md)
- [Model architecture](docs/model_architecture.md)
- [Training](docs/training.md)
- [Multiple live instances](docs/multi_instance.md)
- [Boss configuration](docs/boss_configs.md)
