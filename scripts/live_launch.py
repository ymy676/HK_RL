#!/usr/bin/env python
"""Launch the live game process(es) for a new run, then stop.

This writes a fresh run directory, starts one Hollow Knight process per instance, and
waits until every instance's state file is receiving frames.  It never trains; start the
training loop separately with ``scripts/live_train.py``::

    python scripts/live_launch.py --instances 2
    LAUNCH OK: 2/2 instances ready
    next: python scripts/live_train.py --run "<run directory>" --rollouts 1

The run directory holds the per-process mod configs (``instances/``), the registry
(``instances.json``) and the generated live training config (``train.yaml``).  Games are
left running so the next command can train against them.

``--dry-run`` writes and prints the configuration without launching anything.  The
low-level launcher with explicit ids/ports/state paths remains
``scripts/launch_live_instances.py``; this script adds the fresh-run convention, automatic
ports, the readiness wait and the split into launch vs train.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from live_common import (
    DEFAULT_GAME_EXE,
    DEFAULT_TEMPLATE,
    ConfigError,
    ensure_live_reset,
    fail,
    free_base_port,
    new_prefix,
    new_run_dir,
    patched_template,
    prune_run_state_artifacts,
    wait_ready,
    write_template,
)
from launch_live_instances import (
    _load_template,
    _write_registry,
    assign_instance_roles,
    build_plans,
    check_ports,
    default_eval_instances,
    launch,
    write_plans,
    write_training_config,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="live_launch.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--instances", type=int, default=2,
                        help="how many game processes to launch (default: 2)")
    parser.add_argument("--template", default=str(DEFAULT_TEMPLATE),
                        help="training YAML to derive the run from (default: %(default)s)")
    parser.add_argument("--boss", default=None,
                        help="derive the run from configs/bosses/NAME instead of --template")
    parser.add_argument("--boss-scene", default=None,
                        help="Hall of Gods scene to enter on every reset, e.g. GG_Hornet_1; "
                             "required when the template does not already name one")
    parser.add_argument("--no-reset", action="store_true",
                        help="do not inject a fight reset; the game stays where the save "
                             "loaded (a workshop episode, not a fight)")
    parser.add_argument("--run-dir", default="runs/live_auto",
                        help="parent directory for this run (default: %(default)s)")
    parser.add_argument("--base-port", type=int, default=None,
                        help="first receiver port (default: first free block from 18041)")
    parser.add_argument("--save-slot", type=int, default=None,
                        help="save slot 0..4 (default: the newest user*.dat)")
    parser.add_argument("--game-exe", default=DEFAULT_GAME_EXE,
                        help="Hollow Knight executable (default: this install)")
    parser.add_argument("--prefix", default=None,
                        help="instance-id prefix (default: a random rXXXXXX_)")
    parser.add_argument("--state-file-max-mb", type=float, default=64.0,
                        help="clear whenever the state file reaches this size "
                             "(0 disables; default: %(default)s)")
    parser.add_argument("--ready-timeout", type=float, default=120.0,
                        help="seconds to wait for every instance to produce frames "
                             "(default: %(default)s)")
    parser.add_argument("--eval-instances", type=int, default=None,
                        help="make N instances evaluation instances, preferring the rendered "
                             "window; they run the deterministic policy, never enter the "
                             "rollout, and training never resets them (default: 1 when "
                             "--instances >= 2, so the window is the eval instance; else 0). "
                             "A rendered eval instance is continuous: it fights on, resetting "
                             "when a fight ends, instead of pausing between eval passes.")
    parser.add_argument("--keep-runs", type=int, default=5,
                        help="delete state files from all but the newest N run "
                             "directories before launching (0 disables; default: %(default)s)")
    parser.add_argument("--render", choices=("first", "all", "none"), default="first",
                        help="which instances get a rendered window: first (default, "
                             "instance 1 only), all, or none.  The others run with "
                             "-batchmode -nographics and their own log under <run>/logs.")
    parser.add_argument("--emit-terrain", choices=("auto", "on", "off"), default="auto",
                        help="whether each game process writes the terrain array.  auto "
                             "(default) emits it unless the training template sets "
                             "training.model.use_terrain_encoder: false; off forces it off "
                             "for timing experiments")
    parser.add_argument("--time-scale", type=float, default=3.0,
                        help="Time.timeScale every headless instance holds (default: 3); a "
                             "rendered instance stays at 1.  Written to the mod configs and, "
                             "as episode.game_speed, to the training config.  1 disables it.")
    parser.add_argument("--dry-run", action="store_true",
                        help="write the configuration, print it, and stop before launching")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.boss and args.template != str(DEFAULT_TEMPLATE):
        return fail("--boss and --template are mutually exclusive")
    if args.no_reset and args.boss_scene:
        return fail("--no-reset and --boss-scene are mutually exclusive")
    if args.instances < 1:
        return fail("--instances must be >= 1")
    eval_instances = (
        default_eval_instances(args.instances)
        if args.eval_instances is None
        else int(args.eval_instances)
    )
    if not (0 <= eval_instances < args.instances):
        return fail(
            "--eval-instances must be at least 0 and leave a training instance "
            f"(got {eval_instances} for {args.instances} instance(s)); the rendered window is "
            "chosen for evaluation first, so use --instances N+1 for N eval instances"
        )

    game_exe = Path(args.game_exe)
    if not game_exe.is_file():
        return fail(f"--game-exe does not exist: {game_exe}")
    if not args.boss and not Path(args.template).is_file():
        return fail(f"--template does not exist: {args.template}")

    document = _load_template(boss=args.boss, template=None if args.boss else args.template)
    try:
        document, reset_summary = ensure_live_reset(
            document, boss_scene=args.boss_scene, no_reset=args.no_reset
        )
    except ConfigError as exc:
        return fail(str(exc))

    run_dir = new_run_dir(args.run_dir)
    if args.keep_runs < 0:
        return fail("--keep-runs must be >= 0")
    pruned, freed = prune_run_state_artifacts(
        args.run_dir, keep_runs=args.keep_runs, apply=True, protected=[run_dir])
    if pruned:
        print(f"[prune]  removed {len(pruned)} state file(s) "
              f"({freed / (1024 * 1024):,.1f} MiB) from older runs")
    prefix = args.prefix or new_prefix()
    base_port = args.base_port or free_base_port(args.instances)
    if args.emit_terrain == "auto":
        model_block = ((document.get("training") or {}).get("model") or {})
        emit_terrain = bool(model_block.get("use_terrain_encoder", True))
    else:
        emit_terrain = args.emit_terrain == "on"

    plans = build_plans(
        count=args.instances,
        run_dir=run_dir,
        base_port=base_port,
        id_prefix=prefix,
        save_slot=args.save_slot,
        auto_load_save=True,
        clear_on_fight_end=True,
        state_file_max_bytes=int(args.state_file_max_mb * 1024 * 1024),
        emit_terrain=emit_terrain,
        render=args.render,
        time_scale=args.time_scale,
    )
    problems = check_ports(plans)
    if problems:
        return fail("; ".join(problems))
    write_plans(plans)

    patched = patched_template(document, run_dir)
    write_template(patched, run_dir / "template.yaml")
    train_yaml = write_training_config(
        plans, patched, run_dir / "train.yaml", eval_instances=eval_instances,
    )
    (run_dir / "checkpoints").mkdir(exist_ok=True)

    print(f"[setup]  run directory {run_dir}")
    print(f"[setup]  terrain emitted by the producer: {emit_terrain}")
    print(f"[setup]  reset {reset_summary}")
    roles = assign_instance_roles(plans, eval_instances)
    for plan in plans:
        mode = "window" if plan.render else f"headless -> {plan.player_log_path}"
        print(
            f"         {plan.instance_id:<16s} endpoint={plan.action_endpoint} "
            f"state={plan.state_file_name} save_slot={plan.save_slot} render={mode} "
            f"time_scale={plan.time_scale:g} role={roles[plan.instance_id]}"
        )
    print(f"[setup]  training config {train_yaml}")

    if args.dry_run:
        print("[dry-run] configuration written; nothing launched.")
        return 0

    # launch() returns {instance_id: pid}; keep that mapping intact.
    pids = launch(plans, game_exe, run_dir=run_dir, use_junctions=True)
    _write_registry(plans, pids=pids)

    if not wait_ready(plans, pids, timeout_s=args.ready_timeout):
        print(
            "[launch] FAILED: not every instance is producing frames. The games were left "
            "running for inspection.",
            file=sys.stderr,
        )
        failed_headless = [p.instance_id for p in plans if not p.render]
        if failed_headless:
            print(
                f"[logs]   headless player logs: {run_dir / 'logs'} "
                f"({', '.join(failed_headless)})",
                file=sys.stderr,
            )
            print(
                "[hint]   if a headless instance cannot start under -batchmode, relaunch "
                "with --render all in a fresh run directory",
                file=sys.stderr,
            )
        print(f"[games]  pids {', '.join(str(pid) for pid in pids.values())}", file=sys.stderr)
        return 2

    print(f"LAUNCH OK: {len(plans)}/{len(plans)} instances ready")
    print(f"[run]    {run_dir}")
    print(f"[next]   python scripts/live_train.py --run \"{run_dir}\" --rollouts 1")
    print(f"[games]  left running (pids {', '.join(str(pid) for pid in pids.values())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
