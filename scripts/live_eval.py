#!/usr/bin/env python
"""Run a trained checkpoint on live instances, without training.

The training step and the inference step are separate::

    python scripts/live_launch.py --instances 2
    python scripts/live_eval.py --run runs/live_auto/run_20261101_130141 \\
        --checkpoint runs/live_auto/run_20261101_130141/checkpoints/ckpt_00000050.npz

With no ``--run``, the newest run under ``runs/live_auto`` is used.  The checkpoint's own
configuration rebuilds the model, so the architecture (encoder switches, GRU, widths) does
not have to be repeated on the command line; the selected instances' observation contracts
are checked against it before anything is driven.

The driver is :class:`~training.evaluate.ContinuousEvalRunner`, the same one the trainer uses
for a rendered eval window: the deterministic policy, one fight after another, resetting on
the same terminal conditions as training.  It reads a private copy of the checkpoint weights,
so nothing here mutates the model or writes a rollout.  With a GRU, the hidden state is
per-environment and reset at every fight, exactly as during training.

This script never launches a game and never freezes one.  With ``--run`` it refuses to start
unless the selected instances' processes are alive and their state files are fresh.

Other forms::

    python scripts/live_eval.py --run <run-dir> --instance <id>
    python scripts/live_eval.py --config configs/train_mock.yaml \\
        --instance hollow_knight_0 --checkpoint runs/mock/checkpoints/ckpt_00000010.npz
    python scripts/live_eval.py --run <run-dir> --seconds 120 --close-games
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
import time
from pathlib import Path
from typing import Sequence

from live_common import (
    DEFAULT_RUNS_ROOT,
    ROOT,
    close_games,
    fail,
    instances_status,
    latest_run,
    registry_pids,
    require_torch,
)

from hk_rl_env.action.spec import ACTION_DIM
from hk_rl_env.instances import build_env
from model import ModelCheckpointError, load_model_checkpoint
from training.checkpoint import TrainingCheckpointError, load_training_checkpoint
from training.config import TrainingConfig, load_training_config
from training.evaluate import ContinuousEvalRunner, EvalResult
from training.policy import BernoulliPolicy
from training.trainer import configure_torch_threads, resolve_device

_CKPT_RE = re.compile(r"^ckpt_(\d+)\.npz$")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="live_eval.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--run",
        default=None,
        help="a run directory written by live_launch.py (default: the newest under "
        "--runs-root)",
    )
    source.add_argument(
        "--config",
        default=None,
        help="a training YAML to use directly instead of a run directory (the game-side "
        "readiness check is skipped)",
    )
    parser.add_argument(
        "--runs-root",
        default=str(DEFAULT_RUNS_ROOT),
        help="where to look for the newest run (default: %(default)s)",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="training/model checkpoint to evaluate (default: the latest ckpt_*.npz in the "
        "config's checkpoint_dir, else best.npz)",
    )
    parser.add_argument(
        "--instance",
        action="append",
        default=None,
        metavar="ID",
        help="instance id to drive; repeatable.  Default: every instance whose role is "
        "'eval'",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=0.0,
        help="stop after this many seconds; 0 (the default) runs until Ctrl-C",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=0,
        help="stop after this many finished episodes; 0 (the default) runs until --seconds "
        "or Ctrl-C",
    )
    parser.add_argument(
        "--log-every",
        type=float,
        default=10.0,
        help="print a metrics line every this many seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--max-frame-age",
        type=float,
        default=5.0,
        help="refuse to start when a selected state file is older than this many seconds "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="sample actions instead of taking the deterministic argmax",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=None,
        help="override the config's training.device for this inference run "
        "(default: the config's value)",
    )
    parser.add_argument(
        "--close-games",
        action="store_true",
        help="close the run's game processes when inference ends",
    )
    return parser


def _checkpoint_dir(config: TrainingConfig) -> Path:
    path = Path(config.checkpoint_dir)
    return path if path.is_absolute() else ROOT / path


def _latest_checkpoint(directory: Path) -> Path | None:
    numbered: list[tuple[int, Path]] = []
    if directory.is_dir():
        for path in directory.glob("ckpt_*.npz"):
            match = _CKPT_RE.match(path.name)
            if match is not None:
                numbered.append((int(match.group(1)), path))
    if numbered:
        return max(numbered, key=lambda item: item[0])[1]
    best = directory / "best.npz"
    return best if best.is_file() else None


def _load_model(path: Path, device):
    """Rebuild the architecture a checkpoint was written for, and load its weights.

    A training checkpoint is the normal case.  A model-only checkpoint (``model.save_model_
    checkpoint``) is accepted as a fallback, since both rebuild the architecture from their
    own stored configuration.
    """
    try:
        loaded = load_training_checkpoint(path, device=device, restore_torch_rng=False)
        return loaded.model, loaded.rollout_index
    except TrainingCheckpointError as training_error:
        try:
            loaded = load_model_checkpoint(path, device=device)
            return loaded.model, int(loaded.step)
        except ModelCheckpointError:
            raise training_error


def _select_instances(instances, config: TrainingConfig, requested: Sequence[str] | None):
    by_id = {cfg.instance_id: cfg for cfg in instances.instances}
    if requested:
        ordered = list(dict.fromkeys(requested))  # preserve order, drop repeats
        missing = sorted(set(ordered) - set(by_id))
        if missing:
            return None, f"unknown instance id(s) {missing}; configured are {sorted(by_id)}"
        return [by_id[instance_id] for instance_id in ordered], None

    eval_ids = config.eval_instance_ids(instances)
    if not eval_ids:
        return None, (
            "no instance has the 'eval' role in this configuration; pass --instance ID to "
            "drive one explicitly"
        )
    return [by_id[instance_id] for instance_id in eval_ids], None


def _check_selected_ready(run_dir: Path, selected_ids: Sequence[str], max_age_s: float) -> bool:
    ok, problems = instances_status(run_dir, max_age_s=max_age_s)
    wanted = set(selected_ids)
    healthy = {line.split(":", 1)[0] for line in ok}
    relevant = [problem for problem in problems if problem.split(":", 1)[0] in wanted]
    for line in ok:
        if line.split(":", 1)[0] in wanted:
            print(f"[live]   {line}", flush=True)
    if relevant:
        for problem in relevant:
            print(f"[live]   {problem}", file=sys.stderr)
    missing = sorted(wanted - healthy)
    if missing:
        for instance_id in missing:
            print(
                f"[live]   {instance_id}: not present/healthy in instances.json",
                file=sys.stderr,
            )
    return not relevant and not missing


def _format(result: EvalResult) -> str:
    line = (
        f"[eval] {result.duration_s:6.1f}s  decisions {result.decisions:>6d}  "
        f"fights {result.episodes:>4d}  wins {result.boss_defeated:>4d}  "
        f"hitless {result.hitless_episodes:>4d}  hits {result.mean_player_hits:>5.2f}  "
        f"hp {result.boss_hp_decrease:>9.1f}  return {result.mean_return:>8.3f}"
    )
    if result.errors:
        instance_id, message = next(iter(result.errors.items()))
        line += f"  errors {len(result.errors)} ({instance_id}: {message})"
    return line


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.seconds < 0:
        return fail("--seconds must be >= 0")
    if args.episodes < 0:
        return fail("--episodes must be >= 0")
    if args.log_every <= 0:
        return fail("--log-every must be > 0")
    bad = require_torch()
    if bad is not None:
        return bad

    if args.config:
        config_path = Path(args.config).resolve()
        if not config_path.is_file():
            return fail(f"--config does not exist: {config_path}")
        run_dir = config_path.parent
        print(f"[config] {config_path}", flush=True)
    else:
        run_dir = Path(args.run).resolve() if args.run else latest_run(args.runs_root)
        if run_dir is None:
            return fail(
                f"no run with train.yaml under {args.runs_root}; start one with "
                "python scripts/live_launch.py --instances 2"
            )
        config_path = run_dir / "train.yaml"
        if not config_path.is_file():
            return fail(f"no train.yaml in {run_dir}")
        print(f"[run]    {run_dir}", flush=True)

    try:
        instances, config = load_training_config(config_path)
    except Exception as exc:  # noqa: BLE001 - configuration errors are the caller's
        return fail(f"could not load {config_path}: {type(exc).__name__}: {exc}")

    selected, problem = _select_instances(instances, config, args.instance)
    if problem is not None:
        return fail(problem)
    assert selected is not None

    checkpoint = Path(args.checkpoint) if args.checkpoint else _latest_checkpoint(
        _checkpoint_dir(config)
    )
    if checkpoint is None:
        return fail(
            f"no checkpoint found under {_checkpoint_dir(config)}; pass --checkpoint PATH"
        )
    if not checkpoint.is_file():
        return fail(f"checkpoint does not exist: {checkpoint}")

    try:
        device = resolve_device(args.device or config.device)
    except Exception as exc:  # noqa: BLE001 - an unavailable device is a startup error
        return fail(str(exc))
    configure_torch_threads(config.torch_threads)
    eval_device = None
    if config.eval.device is not None:
        try:
            eval_device = resolve_device(config.eval.device)
        except Exception as exc:  # noqa: BLE001 - an unavailable eval device is a startup error
            return fail(str(exc))
    try:
        model, rollout_index = _load_model(checkpoint, device)
    except Exception as exc:  # noqa: BLE001 - incompatible checkpoints are a hard stop
        return fail(
            f"could not load {checkpoint}: {type(exc).__name__}: {exc}.  Checkpoints written "
            "before the current model/observation format are rejected; train a new one."
        )

    if model.num_actions != ACTION_DIM:
        return fail(
            f"the checkpoint has {model.num_actions} action slot(s), but the environment's "
            f"action space has {ACTION_DIM}"
        )
    for instance in selected:
        if instance.observation != model.config.observation:
            return fail(
                f"instance {instance.instance_id!r} uses a different observation contract "
                "from the checkpoint; the model would reject its frames.  Use the config "
                "that trained this checkpoint."
            )

    if args.run or not args.config:
        if not _check_selected_ready(
            run_dir, [instance.instance_id for instance in selected], args.max_frame_age
        ):
            return fail(
                "the selected game side is not ready; launch it with scripts/live_launch.py, "
                "wait for the fight to load, or pass --max-frame-age"
            )

    eval_config = config.eval
    if args.stochastic:
        eval_config = dataclasses.replace(eval_config, deterministic=False)

    envs = []
    try:
        for instance in selected:
            envs.append(build_env(instance))
    except Exception as exc:  # noqa: BLE001 - surface construction errors plainly
        for env in envs:
            try:
                env.close()
            except Exception:  # noqa: BLE001 - close must not hide the real error
                pass
        return fail(f"could not build the selected environment(s): {type(exc).__name__}: {exc}")

    policy = BernoulliPolicy(
        model,
        device=device,
        logit_clamp=config.ppo.logit_clamp,
        mask_noop=config.ppo.mask_noop_distribution,
    )
    runner = ContinuousEvalRunner(envs, policy, config=eval_config, device=eval_device)

    print(
        f"[eval]   checkpoint {checkpoint}  (rollout {rollout_index})",
        flush=True,
    )
    print(
        f"[eval]   model use_gru={model.config.use_gru} "
        f"fusion_out={model.config.fusion_output_dim} "
        f"gru_hidden={model.config.gru_hidden_dim} actions={model.num_actions}",
        flush=True,
    )
    print(
        f"[eval]   device={device} deterministic={eval_config.deterministic} "
        f"instances={', '.join(instance.instance_id for instance in selected)}",
        flush=True,
    )

    started = time.monotonic()
    total_episodes = 0
    total_decisions = 0
    total_wins = 0
    total_hitless = 0
    total_hp = 0.0
    total_return = 0.0
    total_hits = 0

    def accumulate(result: EvalResult) -> None:
        nonlocal total_episodes, total_decisions, total_wins, total_hitless
        nonlocal total_hp, total_return, total_hits
        total_episodes += result.episodes
        total_decisions += result.decisions
        total_wins += result.boss_defeated
        total_hitless += result.hitless_episodes
        total_hp += result.boss_hp_decrease
        total_return += result.total_return
        total_hits += result.player_hits

    try:
        runner.start()
        while True:
            if args.seconds:
                remaining = args.seconds - (time.monotonic() - started)
                if remaining <= 0:
                    break
                time.sleep(min(args.log_every, remaining))
            else:
                time.sleep(args.log_every)
            result = runner.snapshot(updates=0)
            accumulate(result)
            print(_format(result), flush=True)
            if args.episodes and total_episodes >= args.episodes:
                break
    except KeyboardInterrupt:
        print("\n[eval]   interrupted", file=sys.stderr)
    finally:
        final = runner.snapshot(updates=0)
        accumulate(final)
        print(_format(final), flush=True)
        if total_episodes:
            print(
                f"[total] fights {total_episodes}  wins {total_wins}  "
                f"hitless {total_hitless}  hp {total_hp:.1f}  "
                f"mean_hits {total_hits / total_episodes:.2f}  "
                f"mean_return {total_return / total_episodes:.3f}",
                flush=True,
            )
        runner.close()

    if args.close_games:
        pids = registry_pids(run_dir)
        if pids:
            outcome = close_games(pids)
            print(
                f"[games]  closed {len(outcome['closed'])} window(s), "
                f"force-killed {len(outcome['killed'])} headless process(es)",
                flush=True,
            )
        else:
            print("[games]  no pids recorded; close the windows yourself", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
