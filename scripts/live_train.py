#!/usr/bin/env python
"""Start training against a live run created by ``scripts/live_launch.py``.

The launch and training steps are separate::

    python scripts/live_launch.py --instances 2
    python scripts/live_train.py --rollouts 1

With no ``--run``, the newest run under ``runs/live_auto`` is used.  The script checks
that every game process recorded in that run's ``instances.json`` is still alive and that
its state file is still being written, then runs ``python -m training.cli train`` with
this interpreter.  It never launches a game.

Other forms::

    python scripts/live_train.py --run runs/live_auto/run_20261021_223000 --rollouts 5
    python scripts/live_train.py --config path/to/train.yaml --rollouts 1
    python scripts/live_train.py --close-games

``--rollouts N`` is the total number of rollouts for this run, not an increment (see
``training.cli train --help``).  With ``--config`` the game-side pre-check is skipped,
because an arbitrary config need not come from ``live_launch.py``.

``--recycle-every N`` trains a long run in chunks, replacing the game processes between
chunks and resuming each chunk from the previous chunk's final checkpoint.  Recycling is on
by default at **20 rollouts**: a game process accumulates loaded objects and committed memory
over a long session, so every scene reload's ``UnloadUnusedAssets`` grows with it (direct
resets drifted from ~1 s to ~7 s over 8.5 hours); a fresh process restores the startup cost.
The games are recycled once before the first chunk as well, which also recovers instances a
previous chunk lost.  ``--recycle-reset-over`` (default 2 s) reads the receiver's recent reset
durations after each chunk and halves the next chunk when the game is drifting; ``0`` disables
recycling entirely.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from live_common import (
    DEFAULT_GAME_EXE,
    DEFAULT_RUNS_ROOT,
    ROOT,
    alive,
    close_games,
    fail,
    force_kill_pids,
    instances_status,
    latest_run,
    registry_pids,
    require_torch,
    run_training,
    summarize,
    wait_pids_gone,
    wait_ready,
)

from launch_live_instances import plans_from_registry, relaunch


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="live_train.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--run", default=None,
                        help="a run directory written by live_launch.py "
                             "(default: the newest under --runs-root)")
    parser.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT),
                        help="where to look for the newest run (default: %(default)s)")
    parser.add_argument("--config", default=None,
                        help="training YAML to use directly instead of a run directory")
    parser.add_argument("--rollouts", type=int, default=None,
                        help="override training.total_rollouts for this run")
    parser.add_argument("--max-frame-age", type=float, default=5.0,
                        help="refuse to start when a state file is older than this many "
                             "seconds (default: %(default)s)")
    parser.add_argument("--close-games", action="store_true",
                        help="ask the game windows to close gracefully when training ends")
    parser.add_argument("--recycle-every", type=int, default=20,
                        help="recycle the game processes after this many rollouts: close "
                             "them, relaunch them from the run's instances.json, wait for "
                             "fresh frames and resume from the latest checkpoint.  This is "
                             "on by default (20) because every scene reload drifts from ~1s "
                             "to several seconds as the Unity process accumulates memory. "
                             "0 disables it; a fresh process restores the fast path.  With "
                             "no --rollouts the config's total is used as the absolute end.  "
                             "Both paths resume from the run's latest checkpoint.")
    parser.add_argument("--recycle-reset-over", type=float, default=2.0,
                        help="after a chunk, if the recent median reset duration exceeds "
                             "this many seconds, halve the next chunk (down to 5 rollouts) "
                             "so the drift is caught sooner.  0 disables the adaptive check.")
    parser.add_argument("--game-exe", default=DEFAULT_GAME_EXE,
                        help="Hollow Knight executable used when recycling")
    parser.add_argument("--recycle-ready-timeout", type=float, default=120.0,
                        help="seconds to wait for every relaunched game to write new frames "
                             "(default: %(default)s)")
    parser.add_argument("--allow-no-reset", action="store_true",
                        help="train a live run whose reset is disabled (the game stays where "
                             "the save loaded; usually a workshop episode, not a fight)")
    return parser


def _output_paths(
    config_path: Path,
) -> tuple[Path | None, Path | None, Path | None]:
    """Metrics file, checkpoint directory and TensorBoard directory named by a config."""
    try:
        import yaml

        document = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        training = document.get("training") or {}
        metrics = training.get("metrics_path")
        checkpoints = training.get("checkpoint_dir")
        tensorboard = training.get("tensorboard_dir")
    except Exception:  # noqa: BLE001 - a summary is not worth failing the run over
        return None, None, None

    def resolve(value: Any) -> Path | None:
        if not value:
            return None
        path = Path(str(value))
        return path if path.is_absolute() else ROOT / path

    return resolve(metrics), resolve(checkpoints), resolve(tensorboard)


def _live_reset_problem(config_path: Path) -> str | None:
    """Why this live configuration would never enter a fight, or ``None`` when it will.

    The launcher injects a reset, but a run directory or ``--config`` file can be edited
    afterwards, and a boss folder written for mock use carries ``reset.enabled: false``.  In
    either case the save loads into ``GG_Workshop`` and every "episode" is the knight standing
    in the workshop -- training runs, metrics are written, and there is no fight.  Refusing
    (unless explicitly allowed) turns that into a startup error.
    """
    try:
        import yaml

        document = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001 - a check, not a parse: the trainer reports bad YAML
        return None
    if not isinstance(document, Mapping):
        return None
    instances = document.get("instances") or []
    live = any(
        isinstance(instance, Mapping) and str(instance.get("mode")) == "live"
        for instance in instances
    )
    shared = document.get("shared")
    reset = shared.get("reset") if isinstance(shared, Mapping) else None
    enabled = bool(reset.get("enabled")) if isinstance(reset, Mapping) else False
    if live and not enabled:
        return (
            f"{config_path} has a live instance but reset is disabled: the game stays where "
            "the save loaded (GG_Workshop), so no episode is a fight.  Add shared.reset "
            "(enabled: true, boss_scene: <scene>) or relaunch with scripts/live_launch.py "
            "--boss-scene <scene>.  Pass --allow-no-reset to train there deliberately."
        )
    return None


# --------------------------------------------------------------------- recycling

_CKPT_RE = re.compile(r"^ckpt_(\d+)\.npz$")
_RESET_START_RE = re.compile(r"up=([0-9.]+).*tag=receiver reset (\d+) from session")
_RESET_LIVE_RE = re.compile(r"up=([0-9.]+).*tag=receiver reset (\d+): fight live")


def _total_rollouts(config_path: Path) -> int | None:
    """The configured total, used when ``--rollouts`` is omitted with recycling."""
    try:
        import yaml

        document = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        value = (document.get("training") or {}).get("total_rollouts")
    except Exception:  # noqa: BLE001 - the trainer reports bad YAML
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return int(value)


def recent_reset_median(
    run_dir: str | Path, *, window: int = 50, tail_bytes: int = 200_000
) -> float | None:
    """Median of the most recent receiver-reported reset durations, or ``None``.

    The receiver log is the ground truth for drift: its ``reset <id> from session`` and
    ``reset <id>: fight live`` lines bracket exactly the scene reload.  Reading only each
    log's tail keeps the check proportional to one chunk's work.
    """
    durations: list[float] = []
    for path in sorted((Path(run_dir) / "state").glob("hk_rl_receiver_diag_*.log")):
        try:
            with open(path, "rb") as handle:
                handle.seek(0, 2)
                size = handle.tell()
                handle.seek(max(0, size - tail_bytes))
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            continue
        starts: dict[str, float] = {}
        for line in text.splitlines():
            match = _RESET_START_RE.search(line)
            if match:
                starts[match.group(2)] = float(match.group(1))
                continue
            match = _RESET_LIVE_RE.search(line)
            if match and match.group(2) in starts:
                durations.append(float(match.group(1)) - starts.pop(match.group(2)))
    if not durations:
        return None
    return float(statistics.median(durations[-window:]))


def latest_checkpoint(checkpoint_dir: Path | None) -> tuple[Path | None, int]:
    """The highest-numbered ``ckpt_NNNNNNNN.npz`` and its rollout index."""
    if checkpoint_dir is None:
        return None, 0
    directory = Path(checkpoint_dir)
    best_path: Path | None = None
    best_index = 0
    if directory.is_dir():
        for path in directory.glob("ckpt_*.npz"):
            match = _CKPT_RE.match(path.name)
            if match is None:
                continue
            index = int(match.group(1))
            if index >= best_index:
                best_path, best_index = path, index
    return best_path, best_index


def recycle_games(
    run_dir: Path, game_exe: str | Path, *, ready_timeout: float
) -> bool:
    """Replace every game process in ``run_dir`` with a fresh one.

    The per-instance configs, state files, endpoints and junctions are reused; only the
    processes change, which is what releases the accumulated Unity memory that makes each
    scene load progressively slower.  The registry is rewritten with the new pids by
    :func:`relaunch`, so the next chunk's freezer suspends the right processes.
    """
    try:
        plans = plans_from_registry(run_dir)
    except Exception as exc:  # noqa: BLE001 - a bad registry is a reportable failure
        print(f"[cycle]  cannot read the run registry: {exc}", file=sys.stderr)
        return False
    try:
        pids = registry_pids(run_dir)
    except OSError as exc:
        print(f"[cycle]  cannot read pids from {run_dir / 'instances.json'}: {exc}",
              file=sys.stderr)
        return False

    if pids:
        print(f"[cycle]  closing {len(pids)} game process(es)", flush=True)
        close_games(pids)
        remaining = wait_pids_gone(pids, timeout_s=30.0)
        if remaining:
            print(
                f"[cycle]  {len(remaining)} process(es) did not close; forcing them",
                file=sys.stderr,
            )
            force_kill_pids(remaining)
            remaining = wait_pids_gone(remaining, timeout_s=10.0)
        if remaining:
            print(f"[cycle]  still alive after the close: {remaining}", file=sys.stderr)
            return False

    print(f"[cycle]  relaunching {len(plans)} game process(es)", flush=True)
    try:
        new_pids = relaunch(plans, game_exe, run_dir=run_dir, use_junctions=True)
    except Exception as exc:  # noqa: BLE001 - surface it as a failed cycle
        print(f"[cycle]  relaunch failed: {exc}", file=sys.stderr)
        return False

    ready = wait_ready(plans, new_pids, timeout_s=ready_timeout)
    # One instance exiting at launch used to abort the whole chunk.  It is usually
    # transient -- the windowed instance can lose its window/GPU context across a sleep,
    # and a previous process's single-instance mutex may not have been released yet -- so
    # restart just the instances that are gone and wait again before giving up.
    for attempt in (1, 2):
        if ready:
            break
        dead = [
            plan
            for plan in plans
            if isinstance(new_pids.get(plan.instance_id), int)
            and not alive(new_pids[plan.instance_id])
        ]
        if not dead:
            break
        print(
            f"[cycle]  relaunching {len(dead)} instance(s) that exited at launch "
            f"(attempt {attempt}/2)",
            flush=True,
        )
        time.sleep(3.0)
        try:
            new_pids.update(
                relaunch(
                    plans,
                    game_exe,
                    run_dir=run_dir,
                    use_junctions=True,
                    only=[plan.instance_id for plan in dead],
                )
            )
        except Exception as exc:  # noqa: BLE001 - surface it as a failed cycle
            print(f"[cycle]  relaunch failed: {exc}", file=sys.stderr)
            break
        ready = wait_ready(plans, new_pids, timeout_s=ready_timeout)

    if not ready:
        print("[cycle]  not every relaunched instance produced new frames", file=sys.stderr)
        return False
    print(f"[cycle]  ready: {len(new_pids)} process(es) writing new frames", flush=True)
    return True


def run_recycled(
    config_path: Path,
    run_dir: Path,
    *,
    total: int,
    every: int,
    game_exe: str | Path,
    ready_timeout: float,
    reset_over: float = 0.0,
) -> int:
    """Train ``total`` rollouts in chunks, replacing the games between chunks.

    Each chunk is an ordinary ``training.cli train`` invocation resumed from the previous
    chunk's final checkpoint, so the model, optimiser, counters and best metric carry over;
    only the game processes are fresh.  The chunk length is adaptive: if the receiver's
    recent median reset duration exceeds ``reset_over``, the next chunk is halved (down to
    five rollouts), so a process that drifts faster than expected is recycled sooner.
    """
    _, checkpoint_dir, _ = _output_paths(config_path)
    checkpoint, start = latest_checkpoint(checkpoint_dir)
    if start >= total:
        print(f"[cycle]  nothing to do: {start} of {total} rollout(s) already done")
        return 0

    chunk = int(every)
    while start < total:
        if not recycle_games(run_dir, game_exe, ready_timeout=ready_timeout):
            return 2
        end = min(total, start + chunk)
        checkpoint, _ = latest_checkpoint(checkpoint_dir)
        print(
            f"[cycle]  chunk {start} -> {end} "
            f"(resume: {checkpoint.name if checkpoint is not None else 'fresh model'})",
            flush=True,
        )
        code = run_training(config_path, end, resume=checkpoint)
        if code != 0:
            print(
                f"[cycle]  training exited with {code}; leaving the games running",
                file=sys.stderr,
            )
            return code
        _, after = latest_checkpoint(checkpoint_dir)
        if after <= start:
            print(
                f"[cycle]  no checkpoint advanced past {start}; stopping rather than "
                "repeating the same chunk",
                file=sys.stderr,
            )
            return 3
        start = after
        if reset_over > 0:
            median = recent_reset_median(run_dir)
            if median is None:
                print("[cycle]  reset durations unavailable", flush=True)
            else:
                print(
                    f"[cycle]  recent reset median {median:.2f}s "
                    f"(threshold {reset_over:.2f}s)",
                    flush=True,
                )
                if median > reset_over and chunk > 5:
                    chunk = max(5, chunk // 2)
                    print(
                        f"[cycle]  reset drift exceeded the threshold; next chunk is "
                        f"{chunk} rollout(s)",
                        flush=True,
                    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.run and args.config:
        return fail("--run and --config are mutually exclusive")
    if args.recycle_every < 0:
        return fail("--recycle-every must be >= 0")
    if args.recycle_reset_over < 0:
        return fail("--recycle-reset-over must be >= 0")
    if args.recycle_every > 0 and not Path(args.game_exe).is_file():
        return fail(f"--game-exe does not exist: {args.game_exe}")
    bad = require_torch()
    if bad is not None:
        return bad

    metrics_path: Path | None = None
    checkpoint_dir: Path | None = None
    tensorboard_dir: Path | None = None
    pids: list[int] = []

    if args.config:
        config_path = Path(args.config).resolve()
        if not config_path.is_file():
            return fail(f"--config does not exist: {config_path}")
        run_dir = config_path.parent
        metrics_path, checkpoint_dir, tensorboard_dir = _output_paths(config_path)
        print(f"[config] {config_path}", flush=True)
        problem = _live_reset_problem(config_path)
        if problem is not None:
            if not args.allow_no_reset:
                return fail(problem)
            print(f"[live]   WARNING {problem}", file=sys.stderr)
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
        # The run's output paths are needed here too: the non-recycled path resumes from
        # the latest checkpoint in this directory (see the branch below).
        metrics_path, checkpoint_dir, tensorboard_dir = _output_paths(config_path)
        problem = _live_reset_problem(config_path)
        if problem is not None:
            if not args.allow_no_reset:
                return fail(problem)
            print(f"[live]   WARNING {problem}", file=sys.stderr)

        print(f"[run]    {run_dir}", flush=True)
        if args.recycle_every > 0:
            # The games are replaced before the first chunk, so their current state -- and
            # whether a previous chunk lost an instance -- does not have to be healthy.
            if not (run_dir / "instances.json").is_file():
                return fail(
                    f"--recycle-every needs {run_dir / 'instances.json'} (a run written by "
                    "scripts/live_launch.py) to relaunch the games from"
                )
            print("[live]   recycling the games before the first chunk", flush=True)
        else:
            ok, problems = instances_status(run_dir, max_age_s=args.max_frame_age)
            for line in ok:
                print(f"[live]   {line}")
            if problems:
                for problem in problems:
                    print(f"[live]   {problem}", file=sys.stderr)
                return fail(
                    "the game side is not ready; launch it with scripts/live_launch.py or "
                    "wait for the fight to load"
                )
        pids = registry_pids(run_dir)

    if args.config and args.recycle_every > 0 and not (run_dir / "instances.json").is_file():
        print(
            "[cycle]  no instances.json beside --config; recycling is disabled for this run",
            file=sys.stderr,
        )
        args.recycle_every = 0

    if args.recycle_every > 0 and args.rollouts is None:
        args.rollouts = _total_rollouts(config_path)
        if args.rollouts is None:
            return fail(
                "--recycle-every needs an absolute --rollouts total, or a config whose "
                "training.total_rollouts is set"
            )

    if args.recycle_every > 0:
        code = run_recycled(
            config_path,
            run_dir,
            total=int(args.rollouts),
            every=args.recycle_every,
            reset_over=args.recycle_reset_over,
            game_exe=args.game_exe,
            ready_timeout=args.recycle_ready_timeout,
        )
    else:
        # No recycling, but still a *continuation*: the run's latest checkpoint is the
        # resume point.  Starting a non-recycled chunk from scratch silently restarted a
        # finished run once, so this path resumes explicitly rather than relying on the
        # recycled path to do it.
        checkpoint, start = latest_checkpoint(checkpoint_dir)
        if checkpoint is not None:
            print(f"[train]  resuming from {checkpoint.name} at rollout {start}", flush=True)
        code = run_training(config_path, args.rollouts, resume=checkpoint)
    summarize(
        run_dir,
        code,
        metrics_path=metrics_path,
        checkpoint_dir=checkpoint_dir,
        tensorboard_dir=tensorboard_dir,
    )
    if args.close_games:
        try:
            pids = registry_pids(run_dir)
        except OSError:
            pids = {}
        if pids:
            outcome = close_games(pids)
            summary = (
                f"[games]  closed {len(outcome['closed'])} window(s), "
                f"force-killed {len(outcome['killed'])} headless process(es)"
            )
            if outcome["gone"]:
                summary += f", {len(outcome['gone'])} already gone"
            print(summary)
            if outcome["stubborn"]:
                stubborn = ", ".join(str(pid) for pid in outcome["stubborn"])
                print(
                    f"[games]  {len(outcome['stubborn'])} process(es) did not close: "
                    f"{stubborn}",
                    file=sys.stderr,
                )
        else:
            print("[games]  no pids recorded; close the windows yourself")
    else:
        hint = f"pids {', '.join(str(pid) for pid in pids)}" if pids else "not recorded"
        print(f"[games]  left running ({hint}); pass --close-games to close them")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
