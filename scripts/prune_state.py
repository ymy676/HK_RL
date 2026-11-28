#!/usr/bin/env python
"""Delete old Hollow Knight RL artifacts, and prove what would go first.

Two sources of clutter, one tool:

* **run directories** (``runs/live_auto/run_*``) -- state files from old runs live in
  ``<run>/state/`` since the launcher started writing them there.  Only the newest
  ``--keep-runs`` runs keep their files; checkpoints, metrics and configs are never
  touched.
* **the game's save directory** (``%USERPROFILE%\\AppData\\LocalLow\\Team Cherry\\
  Hollow Knight``) -- the historical location.  Current runs no longer write there, so
  everything matching the artifact patterns is stale.  The newest ``--keep-newest-state``
  state files may be kept for ``scripts/extract_vocabularies.py``.

The default is a dry run: it prints what it would delete and the total.  Pass ``--apply``
to delete.  Files modified within ``--min-age-minutes`` are skipped, because a running
producer opens its stream with FILE_SHARE_DELETE -- deleting a live file would succeed
and silently truncate the training stream.  ``--force`` ignores the age guard.

Usage::

    python scripts/prune_state.py                      # dry run, both locations
    python scripts/prune_state.py --apply              # delete
    python scripts/prune_state.py --keep-runs 2 --keep-newest-state 0 --apply
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hk_rl_env.config import state_directory  # noqa: E402
from live_common import (  # noqa: E402
    DEFAULT_RUNS_ROOT,
    prune_directory_artifacts,
    prune_run_state_artifacts,
)


def _mib(size: int) -> str:
    return f"{size / (1024 * 1024):,.1f} MiB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="prune_state.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--apply", action="store_true",
                        help="delete; without it this is a dry run")
    parser.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT),
                        help="run directories to prune (default: %(default)s)")
    parser.add_argument("--keep-runs", type=int, default=5,
                        help="keep state files of the newest N runs (default: %(default)s)")
    parser.add_argument("--no-runs", action="store_true",
                        help="do not look at run directories")
    parser.add_argument("--game-save-dir", default=str(state_directory()),
                        help="legacy save directory to clean (default: the game's "
                             "persistentDataPath)")
    parser.add_argument("--no-game-save-dir", action="store_true",
                        help="do not look at the game's save directory")
    parser.add_argument("--keep-newest-state", type=int, default=1,
                        help="keep this many newest state files in the save directory "
                             "(default: %(default)s)")
    parser.add_argument("--min-age-minutes", type=float, default=10.0,
                        help="skip files modified this recently (default: %(default)s)")
    parser.add_argument("--force", action="store_true",
                        help="ignore --min-age-minutes (only for a stopped game)")
    args = parser.parse_args(argv)

    if args.keep_runs < 0:
        print("error: --keep-runs must be >= 0", file=sys.stderr)
        return 2
    if args.keep_newest_state < 0:
        print("error: --keep-newest-state must be >= 0", file=sys.stderr)
        return 2

    total = 0
    count = 0
    mode = "deleting" if args.apply else "would delete"

    if not args.no_runs:
        removed, freed = prune_run_state_artifacts(
            args.runs_root, keep_runs=args.keep_runs, apply=args.apply)
        total += freed
        count += len(removed)
        print(f"[runs]  {args.runs_root}: {mode} {len(removed)} file(s), {_mib(freed)}",
              flush=True)
        for path in removed[:20]:
            print(f"        {path}")
        if len(removed) > 20:
            print(f"        ... and {len(removed) - 20} more")

    if not args.no_game_save_dir:
        removed, freed = prune_directory_artifacts(
            args.game_save_dir,
            keep_newest_state=args.keep_newest_state,
            min_age_minutes=0.0 if args.force else args.min_age_minutes,
            apply=args.apply,
        )
        total += freed
        count += len(removed)
        print(f"[save]  {args.game_save_dir}: {mode} {len(removed)} file(s), "
              f"{_mib(freed)}", flush=True)
        for path in removed[:20]:
            print(f"        {path.name}")
        if len(removed) > 20:
            print(f"        ... and {len(removed) - 20} more")

    print(f"total: {count} file(s), {_mib(total)}"
          + ("" if args.apply else " -- dry run; pass --apply to delete"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
