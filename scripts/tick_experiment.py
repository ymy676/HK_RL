#!/usr/bin/env python
"""Measure a wall-clock tick loop on live instances -- the split-inference experiment.

This does **not** train and does **not** reset fights.  It answers one question on a
running run: at a given tick rate, can one read -> build -> batch-infer -> submit
round trip fit inside the period at p95/p99, and what decision rate does the game
clock actually deliver?

    python scripts/live_launch.py --instances 2
    python scripts/tick_experiment.py --instances 2 --tick-hz 27 --duration 30

The report keeps the full distribution, not a mean: tick duration, inference
duration, overruns (tick longer than the period), re-phases, the reason each instance
produced no frame, and the game-time ``dt`` between the frames the policy acted on.
It is written as JSON next to the run and printed as a short table.

Start with 1-2 instances.  Only after p95 fits inside the period at that width does
widening to all instances mean anything, because a tick is shared by every instance.

The loop never waits for a decision frame and never blocks on an ack: it takes the
newest frame each tick (``JsonlStateReader.read_latest``), infers every ready instance
in one batch, submits, and drains acknowledgements without waiting.  A tick with no
fresh frame produces no transition and leaves the previous (level-based) action held.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from live_common import DEFAULT_RUNS_ROOT, fail, latest_run, require_torch

from hk_rl_env.action import resolve_action
from hk_rl_env.config import Mode
from hk_rl_env.envs.hk_env import build_action_client, build_state_source
from hk_rl_env.observation.builder import ObservationBuilder
from hk_rl_env.state.reader import LatestRead
from model import HollowKnightActorCritic, ModelCheckpointError, load_model_checkpoint
from model.validation import ModelInputError
from training.checkpoint import TrainingCheckpointError, load_training_checkpoint
from training.config import load_training_config
from training.policy import BernoulliPolicy
from training.tickloop import run_tick_loop
from training.trainer import configure_torch_threads, resolve_device


class LiveTickEnv:
    """One live instance wired to the loop: newest frame in, action out."""

    def __init__(self, config, builder: ObservationBuilder, *, send_actions: bool = True) -> None:
        self.instance_id = config.instance_id
        self.config = config
        self.source = build_state_source(config)
        self.client = build_action_client(config)
        self.builder = builder
        self.send_actions = send_actions
        self.hidden = None
        self.submitted = 0
        #: Observation-side counters for the report: how much terrain the frames
        #: actually carried, and how often the boss FSM was outside the vocabulary.
        self.frames = 0
        self.terrain_raw_sum = 0
        self.terrain_raw_max = 0
        self.unknown_boss_fsm_max = 0

    def read_latest(self) -> LatestRead:
        return self.source.read_latest()

    def observe(self, frame) -> Mapping[str, Any]:
        observation, stats = self.builder.build(frame)
        self.frames += 1
        self.terrain_raw_sum += stats.n_terrain_raw
        self.terrain_raw_max = max(self.terrain_raw_max, stats.n_terrain_raw)
        self.unknown_boss_fsm_max = max(self.unknown_boss_fsm_max, stats.unknown_boss_fsm)
        return observation

    def submit(self, step, *, frame_id: int | None = None) -> None:
        if not self.send_actions:
            self.hidden = getattr(step, "hidden_out", None)
            return
        resolved = resolve_action(step.action, self.config.action)
        self.client.send_action(
            resolved.vector,
            resolved.buttons,
            inputs=resolved.inputs,
            observation_frame_id=frame_id,
        )
        self.hidden = getattr(step, "hidden_out", None)
        self.submitted += 1

    def pump(self) -> None:
        self.client.pump()

    def close(self) -> None:
        for resource in (self.source, self.client):
            try:
                resource.close()
            except Exception:  # noqa: BLE001 - closing must not mask the report
                pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tick_experiment.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run", default=None,
        help="run directory written by live_launch.py (default: the newest under "
             "--runs-root)",
    )
    parser.add_argument(
        "--runs-root", default=str(DEFAULT_RUNS_ROOT),
        help="where to look for the newest run (default: %(default)s)",
    )
    parser.add_argument(
        "--config", default=None,
        help="training YAML to use directly instead of a run directory",
    )
    parser.add_argument(
        "--instances", type=int, default=2,
        help="how many live instances to drive (default: 2; widen only after p95 fits)",
    )
    parser.add_argument(
        "--tick-hz", type=float, default=None,
        help="wall-clock ticks per second (default: decisions_per_second * game_speed "
             "from the run config, i.e. 9 * 3 = 27 for a 3x run)",
    )
    parser.add_argument(
        "--duration", type=float, default=30.0,
        help="seconds to measure (default: %(default)s)",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="training/model checkpoint (default: the newest under <run>/checkpoints; "
             "without one the architecture runs with its initial weights)",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="cpu",
        help="device for inference (default: cpu).  The model is small and the CPU path "
             "has no host-sync cost, so it beats a GPU shared with the game processes; "
             "pass --device cuda to measure the GPU path",
    )
    parser.add_argument(
        "--torch-threads", type=int, default=None,
        help="torch.set_num_threads value for CPU inference (default: 1 on CPU, torch's "
             "own on CUDA).  The forward is tiny and eight game processes already saturate "
             "the CPU; torch's large default pool thrashes (measured: 19.1 ms with the "
             "default pool vs 9.8 ms with one thread under full load)",
    )
    parser.add_argument(
        "--no-actions", action="store_true",
        help="measure the loop without transmitting actions (the game keeps whatever "
             "it was doing; inference still runs)",
    )
    parser.add_argument(
        "--no-checkpoint", action="store_true",
        help="build the model from the config's architecture with initial weights instead "
             "of loading a checkpoint (needed for a terrain-off timing run when the only "
             "checkpoint has a terrain encoder)",
    )
    parser.add_argument(
        "--refused-cooldown", type=float, default=0.0,
        help="seconds to keep an instance out of the batch after the model refuses its "
             "observation.  0 (the default) parks it for the rest of the run: retrying a "
             "dead instance every cooldown costs a failed batch plus N individual "
             "forwards each time.  A positive value retries it after that many seconds",
    )
    parser.add_argument(
        "--reset-first", action="store_true",
        help="restart each instance's configured fight before measuring (the random "
             "weights of a checkpoint-less run die quickly, and a dead player's frames "
             "carry no usable boss)",
    )
    parser.add_argument(
        "--no-warmup", action="store_true",
        help="skip the untimed warmup forward.  Without it, CUDA's first call pays "
             "one-time kernel/context setup (about a second) inside the measurement",
    )
    parser.add_argument(
        "--ready-timeout", type=float, default=30.0,
        help="seconds to wait for every instance's state file to deliver frames "
             "(default: %(default)s)",
    )
    parser.add_argument(
        "--max-frame-age", type=float, default=2.0,
        help="a state file older than this counts as not ready (default: %(default)s)",
    )
    parser.add_argument(
        "--include-ticks", action="store_true",
        help="write every tick record, not only the summary (much larger)",
    )
    parser.add_argument(
        "--output", default=None,
        help="JSON report path (default: <run>/tick_experiment_<timestamp>.json)",
    )
    return parser


def _resolve_config_path(args) -> tuple[Path, Path | None]:
    if args.config:
        config_path = Path(args.config)
        if not config_path.is_file():
            raise RuntimeError(f"--config does not exist: {config_path}")
        return config_path, None
    run_dir = Path(args.run) if args.run else latest_run(args.runs_root)
    if run_dir is None or not run_dir.is_dir():
        raise RuntimeError(f"no run directory found under {args.runs_root}")
    config_path = run_dir / "train.yaml"
    if not config_path.is_file():
        raise RuntimeError(f"{run_dir} has no train.yaml")
    return config_path, run_dir


def _registry_emit_terrain(run_dir: Path | None) -> dict[str, bool]:
    """Per-instance ``emit_terrain`` from the run registry; True when it is absent."""
    if run_dir is None:
        return {}
    path = Path(run_dir) / "instances.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, bool] = {}
    for entry in payload.get("instances") or []:
        if isinstance(entry, dict) and entry.get("instance_id"):
            out[str(entry["instance_id"])] = bool(entry.get("emit_terrain", True))
    return out


def _newest_checkpoint(run_dir: Path | None) -> Path | None:
    if run_dir is None:
        return None
    candidates = []
    for path in (run_dir / "checkpoints").glob("ckpt_*.npz"):
        try:
            step = int(path.stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        candidates.append((step, path))
    return max(candidates)[1] if candidates else None


def _load_model(config_path: Path, checkpoint: Path | None, device):
    if checkpoint is not None:
        try:
            return load_training_checkpoint(
                checkpoint, device=device, restore_torch_rng=False
            ).model
        except TrainingCheckpointError:
            try:
                return load_model_checkpoint(checkpoint, device=device).model
            except ModelCheckpointError as exc:
                raise RuntimeError(f"cannot load {checkpoint}: {exc}") from exc
    _instances, config = load_training_config(config_path)
    if config.model is None:
        raise RuntimeError(f"{config_path} names no model architecture and no checkpoint")
    return HollowKnightActorCritic(config.model)


def _select_instances(instances, training_config, count: int):
    by_id = {cfg.instance_id: cfg for cfg in instances.instances}
    preferred = [by_id[i] for i in training_config.train_instance_ids(instances) if i in by_id]
    selected = preferred[:count]
    for cfg in instances.instances:
        if len(selected) >= count:
            break
        if cfg not in selected:
            selected.append(cfg)
    if len(selected) < count:
        raise RuntimeError(f"asked for {count} instances, the config has {len(selected)}")
    for cfg in selected:
        if cfg.mode is not Mode.LIVE:
            raise RuntimeError(
                f"instance {cfg.instance_id} is mode {cfg.mode.value}, not live; "
                "run live_launch.py first"
            )
    return selected


def _wait_ready(envs, *, timeout_s: float, max_age_s: float) -> str | None:
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        for env in envs:
            env.read_latest()          # let the reader see the growing file
        ages = {env.instance_id: env.source.age_s() for env in envs}
        if all(age <= max_age_s for age in ages.values()):
            return None
        if time.monotonic() >= deadline:
            return ", ".join(f"{iid}: age {age:.1f}s" for iid, age in ages.items())
        time.sleep(0.2)


def _print_report(summary: Mapping[str, Any]) -> None:
    tick = summary["tick_ms"]
    infer = summary["infer_ms"]
    print(
        f"tick {summary['tick_hz']:.1f} Hz ({summary['period_ms']:.1f} ms) for "
        f"{summary['wall_s']:.1f} s, {len(summary['instances'])} instance(s), "
        f"inference on {summary.get('device', '?')} "
        f"(torch threads {summary.get('torch_threads')})"
    )
    print(
        f"  ticks {summary['ticks']}  actual {summary['actual_hz']:.2f} Hz  "
        f"overruns {summary['overruns']} ({100 * summary['overrun_rate']:.1f}%)  "
        f"rephases {summary['rephases']}  stopped {summary['stopped_reason']}"
    )
    print(
        f"  tick ms    p50 {tick['p50']:6.1f}  p95 {tick['p95']:6.1f}  "
        f"p99 {tick['p99']:6.1f}  max {tick['max']:6.1f}"
    )
    print(
        f"  infer ms   p50 {infer['p50']:6.1f}  p95 {infer['p95']:6.1f}  "
        f"p99 {infer['p99']:6.1f}  max {infer['max']:6.1f}"
    )
    print(f"  statuses   {summary['statuses']}")
    if summary.get("refusals"):
        print(f"  refusals   {summary['refusals']}")
    print(
        f"  terrain    emit={summary.get('emit_terrain') or '<unknown>'}  "
        f"model_encoder={summary.get('use_terrain_encoder')}"
    )
    for instance_id, entry in summary["instances"].items():
        state_dt = entry["state_dt_ms"]
        print(
            f"  {instance_id}: decisions {entry['decisions']}  "
            f"game {entry['decisions_per_game_s']:.2f}/s "
            f"(producer {entry['decisions_per_producer_s']:.2f}/s at "
            f"{entry['game_speed']:g}x)  "
            f"wall {entry['decisions_per_wall_s']:.2f}/s  "
            f"dt p50 {state_dt['p50']:.0f} ms  skipped {entry['lines_skipped']}  "
            f"terrain {entry.get('terrain_entries_mean', 0):.1f}/"
            f"{entry.get('terrain_entries_max', 0)}  "
            f"statuses {entry['statuses']}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    bad = require_torch()
    if bad is not None:
        return bad
    if args.instances < 1:
        return fail("--instances must be >= 1")
    if args.tick_hz is not None and args.tick_hz <= 0:
        return fail("--tick-hz must be > 0")
    if args.duration <= 0:
        return fail("--duration must be > 0")
    if args.refused_cooldown < 0:
        return fail("--refused-cooldown must be >= 0")

    envs: list[LiveTickEnv] = []
    try:
        device = resolve_device(args.device)
        threads = args.torch_threads
        if threads is None and device.type == "cpu":
            # The CPU forward is a few ms of small GEMV/GRU work; torch's default pool
            # oversubscribes cores the eight game processes need and multiplies the
            # context switching (measured 19.1 ms default vs 9.8 ms single-thread).
            threads = 1
        configure_torch_threads(threads)
        config_path, run_dir = _resolve_config_path(args)
        instances, training_config = load_training_config(config_path)
        selected = _select_instances(instances, training_config, args.instances)
        checkpoint = (
            Path(args.checkpoint).resolve()
            if args.checkpoint
            else _newest_checkpoint(run_dir)
        )
        if args.no_checkpoint:
            checkpoint = None
        if checkpoint is not None and not checkpoint.is_file():
            return fail(f"--checkpoint does not exist: {checkpoint}")
        model = _load_model(config_path, checkpoint, device)
        policy = BernoulliPolicy(model, device=device, logit_clamp=20.0)
        tick_hz = args.tick_hz
        if tick_hz is None:
            episode = selected[0].episode
            tick_hz = float(episode.decisions_per_second) * float(episode.game_speed)
            if tick_hz <= 0:
                tick_hz = 27.0
        envs = [
            LiveTickEnv(
                cfg,
                ObservationBuilder(cfg.observation),
                send_actions=not args.no_actions,
            )
            for cfg in selected
        ]
        if args.reset_first:
            for env in envs:
                reset = env.config.reset
                if not reset.enabled or not reset.boss_scene:
                    return fail(f"{env.instance_id}: reset is not configured")
                handle = env.client.send_reset(
                    reset.boss_scene,
                    level=reset.level,
                    timeout_ms=reset.receiver_timeout_ms,
                )
                ok, detail = env.client.wait_for_reset(
                    handle.request_id, timeout=reset.timeout_s
                )
                if not ok:
                    return fail(f"{env.instance_id}: reset failed ({detail})")

        not_ready = _wait_ready(
            envs, timeout_s=args.ready_timeout, max_age_s=args.max_frame_age
        )
        if not_ready is not None:
            return fail(f"instances did not deliver frames: {not_ready}")

        parked_until: dict[str, float] = {}
        refusals: dict[str, dict[str, Any]] = {}

        def note_refusal(env, exc: BaseException) -> None:
            entry = refusals.setdefault(env.instance_id, {"count": 0, "last": ""})
            entry["count"] += 1
            entry["last"] = str(exc).splitlines()[0][:300]
            park(env)

        def park(env) -> None:
            parked_until[env.instance_id] = (
                float("inf")
                if args.refused_cooldown <= 0
                else time.perf_counter() + args.refused_cooldown
            )

        def infer(rows):
            now = time.perf_counter()
            steps: list[Any] = [None] * len(rows)
            active = [
                (index, env, observation)
                for index, (env, observation) in enumerate(rows)
                if parked_until.get(env.instance_id, 0.0) <= now
            ]
            if not active:
                return steps
            observations = [observation for _index, _env, observation in active]
            hidden = (
                [env.hidden for _index, env, _observation in active]
                if policy.is_recurrent
                else None
            )
            try:
                batch_steps = policy.act_batch(observations, hidden=hidden)
                for (index, _env, _observation), step in zip(
                    active, batch_steps, strict=True
                ):
                    steps[index] = step
                return steps
            except ModelInputError:
                # One bad row must not cost the whole batch.  Retry per row, then park a
                # row the model refuses: retrying it on every tick would pay a failed
                # batch plus N individual forwards every tick (the batcher does the same
                # for the collector, which disables the instance instead).
                for index, env, observation in active:
                    try:
                        steps[index] = policy.act(
                            observation,
                            hidden=env.hidden if policy.is_recurrent else None,
                        )
                    except ModelInputError as exc:
                        note_refusal(env, exc)
                        steps[index] = None
                return steps

        if not args.no_warmup:
            # The first CUDA forward loads kernels and builds the context; charging that
            # one-time cost to the experiment would misreport a stall as loop latency.
            # ``_wait_ready`` has just consumed the append, so a frame may take a few
            # milliseconds to arrive -- retry rather than silently skipping the warmup.
            warm: list[tuple[LiveTickEnv, Mapping[str, Any]]] = []
            deadline = time.monotonic() + max(1.0, args.max_frame_age)
            while not warm and time.monotonic() < deadline:
                for env in envs:
                    read = env.read_latest()
                    if read.fresh:
                        warm.append((env, env.observe(read.frame)))
                if not warm:
                    time.sleep(0.01)
            if warm:
                infer(warm)          # result discarded: no action, no hidden advance
                for env in envs:
                    env.pump()

        report = run_tick_loop(
            envs,
            infer,
            tick_hz=tick_hz,
            duration_s=args.duration,
        )
        report.device = str(device)
    except Exception as exc:  # noqa: BLE001 - startup and live errors are the caller's
        return fail(f"{type(exc).__name__}: {exc}")
    finally:
        for env in envs:
            env.close()

    summary = report.summary()
    summary["torch_threads"] = threads
    speeds = {cfg.instance_id: float(cfg.episode.game_speed) for cfg in selected}
    for env in envs:
        entry = summary["instances"].get(env.instance_id)
        if entry is None:
            continue
        frames = max(1, env.frames)
        entry["terrain_entries_mean"] = env.terrain_raw_sum / frames
        entry["terrain_entries_max"] = env.terrain_raw_max
        entry["unknown_boss_fsm_max"] = env.unknown_boss_fsm_max
    summary["refusals"] = refusals
    emit_map = _registry_emit_terrain(
        run_dir if run_dir is not None else Path(config_path).parent
    )
    summary["emit_terrain"] = emit_map
    summary["use_terrain_encoder"] = bool(
        getattr(model.config, "use_terrain_encoder", True)
    )
    mismatched = [
        cfg.instance_id
        for cfg in selected
        if emit_map.get(cfg.instance_id, True) != summary["use_terrain_encoder"]
    ]
    if emit_map and mismatched:
        print(
            "warning: producer emit_terrain does not match the model's "
            f"use_terrain_encoder for {mismatched}; the model will see all-zero terrain "
            "(fine for timing, not for judging the policy)"
        )
    for instance_id, entry in summary["instances"].items():
        speed = speeds.get(instance_id, 1.0)
        entry["game_speed"] = speed
        entry["decisions_per_game_s"] = (
            entry["decisions_per_producer_s"] / speed if speed > 0 else 0.0
        )
    _print_report(summary)
    output = (
        Path(args.output)
        if args.output
        else (run_dir or config_path.parent)
        / f"tick_experiment_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "config": str(config_path),
                    "checkpoint": None if checkpoint is None else str(checkpoint),
                    "device": str(device),
                    "actions": not args.no_actions,
                    **report.as_dict(include_ticks=args.include_ticks),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        return fail(f"could not write {output}: {exc}")
    print(f"report: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
