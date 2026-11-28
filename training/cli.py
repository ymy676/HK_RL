"""Training command line.

Usage::

    python -m training.cli train --config configs/train_mock.yaml
    python -m training.cli train --config configs/train_mock.yaml --rollouts 3
    python -m training.cli train --boss absolute_radiance
    python -m training.cli train --config runs/mock/train.yaml \
        --resume runs/mock/checkpoints/ckpt_00000010.npz
    python -m training.cli describe-config --config configs/train_mock.yaml

``describe-config`` prints the effective configuration and the role of every instance without
building anything, which is the cheap way to check a file before a run.  ``train`` drives the
environments the configuration names -- in ``mock`` mode that is entirely offline; in ``live``
mode it sends input to a running Hollow Knight through the same action channel the rest of the
project uses.  Nothing here launches the game.

``--boss NAME`` loads a whole run from ``configs/bosses/<name>/`` instead of a single file: the
hand-written ``config.yaml`` plus the generated ``vocabulary.yaml``.  ``NAME`` is the producer's
boss name (``bosses[].name`` in a capture, e.g. ``absolute_radiance``), the same name
``scripts/extract_vocabularies.py --boss`` enumerates.  See ``docs/boss_configs.md``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Sequence

from .config import load_boss_training_config, load_training_config
from .trainer import PPOTrainer

__all__ = ["main", "build_parser"]


def _load(args: argparse.Namespace):
    """Load ``(instances, config)`` from whichever of ``--config`` / ``--boss`` was given."""
    if getattr(args, "boss", None):
        return load_boss_training_config(args.boss)
    return load_training_config(args.config)


def cmd_describe_config(args: argparse.Namespace) -> int:
    instances, config = _load(args)
    source = args.boss or args.config
    print(f"instances from {source}:")
    for instance in instances.instances:
        role = config.role_of(instance.instance_id)
        print(
            f"  {instance.instance_id:24s} role={role:6s} mode={instance.mode.value:6s} "
            f"seed={instance.seed}"
        )
    # The resolved weights, after config.yaml, the boss folder's reward.yaml and the
    # dataclass defaults have all been folded together -- the only place to see what a run
    # will actually charge.
    reward = instances.instances[0].reward
    print()
    if all(instance.reward == reward for instance in instances.instances):
        print("reward (all instances):")
        print(json.dumps(dataclasses.asdict(reward), indent=2))
    else:
        for instance in instances.instances:
            print(f"reward ({instance.instance_id}):")
            print(json.dumps(dataclasses.asdict(instance.reward), indent=2))
    print()
    print("training configuration:")
    print(json.dumps(config.to_dict(), indent=2, default=str))
    if config.model is not None:
        observation = config.model.observation
        print()
        print("model architecture:")
        print(f"  encoders (fusion concatenation order): {', '.join(config.model.enabled_encoders)}")
        print(f"  fusion input width: {config.model.fusion_input_dim}")
        heads = (
            f", attention heads: {config.model.attention_heads}"
            if config.model.entity_pooling == "attention"
            else ""
        )
        print(
            f"  entity pooling: {config.model.entity_pooling}{heads}, "
            f"dropout: {config.model.dropout}"
        )
        print(
            f"  recurrent: use_gru={config.model.use_gru}, "
            f"layers={config.model.gru_layers}, "
            f"hidden={config.model.gru_hidden_dim}, "
            f"dropout={config.model.gru_dropout}"
        )
        print(f"  PPO sequence length: {config.ppo.sequence_length} decision(s)")
        print(
            f"  boss_fsm_vocab ({len(observation.boss_fsm_vocab)} token(s)): "
            f"{list(observation.boss_fsm_vocab)}"
        )
    sampling = config.sampling
    print()
    print("runtime:")
    print(
        f"  device: {config.device}  eval device: "
        f"{config.eval.device or 'cpu when training is cuda'}"
    )
    print(f"  torch threads: {config.torch_threads or 'default'}")
    print(
        f"  inference batching: {sampling.batch_inference}  "
        f"batch_size={sampling.inference_batch_size}  "
        f"gather={sampling.inference_gather_ms}ms  "
        f"timeout={sampling.inference_timeout_s}s"
    )
    return 0


def _progress_line(report, total_rollouts: int) -> str:
    """One compact line per rollout: throughput, fights, learning signals.

    This is the live view a long run needs.  Everything here is also in the metrics file (and
    in TensorBoard when configured); the line exists so a run can be watched without parsing
    either, and so the log is not dominated by per-fight environment messages.
    """
    metrics = report.metrics
    sampling = report.sampling
    fights = int(metrics.get("episode/finished", 0.0))
    wins = int(metrics.get("episode/boss_defeated", 0.0))
    win_rate = metrics.get("episode/win_rate", 0.0)
    hp = metrics.get("episode/mean_boss_hp_decrease", 0.0)
    return (
        f"[{report.rollout_index + 1:>5d}/{total_rollouts}] "
        f"tr {sampling.accepted_transitions}/{sampling.target_transitions} "
        f"{sampling.transitions_per_second:.1f}/s | "
        f"fights {fights:>3d} win {wins} ({win_rate:.0%}) hp {hp:>8.1f} | "
        f"ret {metrics.get('episode/mean_return', 0.0):>7.3f} | "
        f"pi {metrics.get('ppo/policy_loss', 0.0):>7.3f} "
        f"v {metrics.get('ppo/value_loss', 0.0):>7.3f} "
        f"KL {metrics.get('ppo/approx_kl', 0.0):>7.4f} | "
        f"{sampling.duration_s:.1f}s"
    )


def cmd_train(args: argparse.Namespace) -> int:
    instances, config = _load(args)
    if args.rollouts is not None:
        config = _with_rollouts(config, args.rollouts)
    if args.checkpoint_dir is not None:
        config = _with_checkpoint_dir(config, args.checkpoint_dir)

    print(
        f"training {len(config.train_instance_ids(instances))} instance(s) for "
        f"{config.total_rollouts} rollout(s), target {config.sampling.target_transitions} "
        f"transitions each, device={config.device}"
    )
    print(f"  training: {', '.join(config.train_instance_ids(instances))}")
    if config.eval.enabled:
        print(f"  eval every {config.eval.interval_updates} updates: "
              f"{', '.join(config.eval_instance_ids(instances))}")
    if config.debug_instance_ids(instances):
        print(f"  debug (not driven here): {', '.join(config.debug_instance_ids(instances))}")

    with PPOTrainer.build(instances, config) as trainer:
        if trainer.freezer is not None:
            print(
                f"  freeze: {len(trainer.freezer.pids)} game process(es) suspended during "
                "each update"
            )
        if args.resume:
            loaded = trainer.load_checkpoint(args.resume)
            print(f"resumed from {args.resume} at rollout {loaded.rollout_index} "
                  f"(policy version {loaded.policy_version}); "
                  f"{max(0, config.total_rollouts - loaded.rollout_index)} rollout(s) remain "
                  f"of {config.total_rollouts}")
        try:
            reports = trainer.train(
                on_report=lambda report: print(
                    _progress_line(report, config.total_rollouts), flush=True
                )
            )
        except KeyboardInterrupt:
            print("\ninterrupted; writing a checkpoint before exiting", file=sys.stderr)
            path = trainer.save_checkpoint()
            print(f"checkpoint: {path}", file=sys.stderr)
            return 130

    if not reports:
        print(
            f"nothing to do: all {config.total_rollouts} configured rollout(s) are already "
            "done (--rollouts sets the total for the run, not the number to add)"
        )
        return 0
    last = reports[-1]
    print()
    print(f"rollouts run: {len(reports)}")
    print(f"  last rollout: {last.accepted_transitions} transitions "
          f"(target {last.sampling.target_transitions}, overshoot {last.sampling.overshoot})")
    print(f"  mean return (finished episodes): "
          f"{last.metrics.get('episode/mean_return', float('nan')):.4f}")
    print(f"  this rollout: {int(last.metrics.get('episode/finished', 0.0))} fight(s), "
          f"{int(last.metrics.get('episode/boss_defeated', 0.0))} win(s), "
          f"mean boss HP decrease "
          f"{last.metrics.get('episode/mean_boss_hp_decrease', float('nan')):.1f}")
    print(f"  all fights: {trainer.fight_wins}/{trainer.fight_index} won "
          f"({(trainer.fight_wins / trainer.fight_index if trainer.fight_index else 0.0):.1%}), "
          f"mean boss HP decrease "
          f"{(trainer.fight_boss_hp_decrease / trainer.fight_index if trainer.fight_index else 0.0):.1f}")
    print(f"  policy loss {last.updates.policy_loss:.4f}, "
          f"value loss {last.updates.value_loss:.4f}, "
          f"entropy {last.updates.entropy:.4f}, approx KL {last.updates.approx_kl:.6f}")
    if last.eval_result is not None:
        print(f"  eval: boss HP decrease {last.eval_result.boss_hp_decrease:.1f}, "
              f"boss defeated {last.eval_result.boss_defeated}")
    checkpoints = [r.checkpoint_path for r in reports if r.checkpoint_path]
    if checkpoints:
        print(f"  latest checkpoint: {checkpoints[-1]}")
    if config.metrics_path:
        print(f"  metrics: {config.metrics_path}")
    return 0


def _with_rollouts(config, rollouts: int):
    import dataclasses

    return dataclasses.replace(config, total_rollouts=int(rollouts))


def _with_checkpoint_dir(config, directory: str):
    import dataclasses

    return dataclasses.replace(config, checkpoint_dir=str(Path(directory)))


def _add_source_arguments(parser: argparse.ArgumentParser, *, what: str) -> None:
    """The ``--config`` / ``--boss`` pair, mutually exclusive and both optional.

    They are optional at parse time and required by :func:`main`, so a run that names neither
    is refused by ``argparse`` with the same message as any other missing argument.
    """
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--config",
        default=None,
        help=f"YAML with training: and instances: ({what})",
    )
    group.add_argument(
        "--boss",
        default=None,
        metavar="NAME",
        help="load from configs/bosses/NAME/ (the producer boss name, e.g. absolute_radiance)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="training", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="run PPO training from a YAML configuration")
    _add_source_arguments(train, what="the whole run")
    train.add_argument("--rollouts", type=int, default=None,
                       help="override training.total_rollouts (the total for the run; with "
                            "--resume that is the total, not the number to add)")
    train.add_argument("--checkpoint-dir", default=None,
                       help="override training.checkpoint_dir")
    train.add_argument("--resume", default=None,
                       help="a training checkpoint to resume from")
    train.set_defaults(func=cmd_train)

    describe = sub.add_parser("describe-config", help="print the effective configuration")
    _add_source_arguments(describe, what="the run to describe")
    describe.set_defaults(func=cmd_describe_config)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
