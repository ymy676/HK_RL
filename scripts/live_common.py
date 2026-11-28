#!/usr/bin/env python
"""Shared helpers for ``live_launch.py`` and ``live_train.py``.

The two scripts share one run layout::

    runs/live_auto/run_<stamp>/
        instances/<id>.json     per-process mod configs (read by the game)
        instances.json          ids, state files, endpoints and pids
        train.yaml              live training config (read by training.cli)
        checkpoints/            written by training
        metrics.jsonl           written by training

Nothing here launches or trains by itself.  It owns the naming, the readiness signal (a
state file receiving frames) and the interpreter check the training step needs.
"""

from __future__ import annotations

import importlib.util
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
for _entry in (ROOT, ROOT / "scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from hk_rl_env.config import ConfigError  # noqa: E402
from launch_live_instances import InstancePlan  # noqa: E402

DEFAULT_GAME_EXE = (
    r"E:\Games\Hollow Knight V 1.5.78.11833\hollow_knight\Hollow Knight\Hollow Knight.exe"
)
DEFAULT_TEMPLATE = ROOT / "runs" / "live_hornet" / "template_hornet.yaml"
DEFAULT_TORCH_PYTHON = r"E:/Users/Matt2/anaconda3/envs/hkrl/python.exe"
DEFAULT_RUNS_ROOT = ROOT / "runs" / "live_auto"


def fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def require_torch() -> int | None:
    """Return an exit code when this interpreter cannot train, else ``None``."""
    if importlib.util.find_spec("torch") is not None:
        return None
    hint = (
        f"run it with the torch interpreter: {DEFAULT_TORCH_PYTHON}"
        if Path(DEFAULT_TORCH_PYTHON).is_file()
        else "install torch or run the hkrl environment's python"
    )
    return fail(f"this interpreter cannot import torch; {hint}")


def free_base_port(count: int, start: int = 18041) -> int:
    """The first base port whose whole block can be bound right now."""
    for base in range(start, 65535 - count, 10):
        ok = True
        for offset in range(count):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                # No SO_REUSEADDR: on Windows it lets a probe succeed on a port
                # another process is already listening on.
                try:
                    probe.bind(("127.0.0.1", base + offset))
                except OSError:
                    ok = False
                    break
        if ok:
            return base
    raise ConfigError(f"no free block of {count} ports from {start}")


def new_run_dir(parent: str | Path) -> Path:
    """Create and return a fresh, absolute ``run_<timestamp>`` directory."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = Path(parent) / f"run_{stamp}"
    suffix = 2
    while candidate.exists():
        candidate = Path(parent) / f"run_{stamp}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate.resolve()


def new_prefix() -> str:
    return f"r{secrets.token_hex(3)}_"


#: Files the two mods write per instance, plus the reader's own target.  Deliberately
#: narrow: the pruner must never touch a save, a checkpoint, a config or a player log.
STATE_ARTIFACT_PATTERNS = (
    "rl_state*.jsonl",
    "rl_discovery*.log",
    "hk_rl_diagnostics*.log",
    "hk_rl_receiver_diag*.log",
    "hk_rl_statues*.json",
)


def state_artifacts(directory: str | Path) -> list[Path]:
    """Every training artifact directly inside ``directory`` (never recursive)."""
    directory = Path(directory)
    found: dict[str, Path] = {}
    for pattern in STATE_ARTIFACT_PATTERNS:
        try:
            matches = directory.glob(pattern)
        except OSError:
            continue
        for path in matches:
            if path.is_file():
                found[str(path)] = path
    return sorted(found.values())


def _run_sort_key(run: Path) -> float:
    for candidate in (run / "train.yaml", run):
        try:
            return candidate.stat().st_mtime
        except OSError:
            continue
    return 0.0


def prune_run_state_artifacts(
    runs_root: str | Path,
    keep_runs: int = 5,
    *,
    apply: bool = False,
    protected: Sequence[str | Path] = (),
) -> tuple[list[Path], int]:
    """Delete state artifacts from every run except the newest ``keep_runs``.

    Only :data:`STATE_ARTIFACT_PATTERNS` are removed, and only from the run directory and
    its ``state/`` subdirectory -- checkpoints, metrics, configs and player logs stay.
    ``keep_runs=0`` keeps nothing (except ``protected``); callers pass the current run so a
    launch never deletes the files it is about to use.  Returns ``(paths, bytes_freed)``.
    """
    if keep_runs < 0:
        raise ConfigError("keep_runs must be >= 0")
    root = Path(runs_root)
    runs = sorted((d for d in root.glob("run_*") if d.is_dir()),
                  key=_run_sort_key, reverse=True)
    keep = {Path(p).resolve() for p in protected}
    removed: list[Path] = []
    freed = 0
    for index, run in enumerate(runs):
        if index < keep_runs or run.resolve() in keep:
            continue
        for directory in (run, run / "state"):
            for path in state_artifacts(directory):
                try:
                    freed += path.stat().st_size
                except OSError:
                    pass
                removed.append(path)
                if apply:
                    try:
                        path.unlink()
                    except OSError:
                        pass
    return removed, freed


def prune_directory_artifacts(
    directory: str | Path,
    *,
    keep_newest_state: int = 0,
    min_age_minutes: float = 10.0,
    apply: bool = False,
) -> tuple[list[Path], int]:
    """Delete HKRL artifacts from one flat directory (the legacy save folder).

    The newest ``keep_newest_state`` ``rl_state*.jsonl`` files survive (give the vocabulary
    extractor a real capture); every other artifact goes.  A file modified within
    ``min_age_minutes`` is skipped without ``force`` unless it is one of the kept ones --
    the producer opens its stream with FILE_SHARE_DELETE, so deleting a live file would
    succeed and silently truncate the training stream.
    """
    directory = Path(directory)
    if keep_newest_state < 0:
        raise ConfigError("keep_newest_state must be >= 0")
    candidates = state_artifacts(directory)
    states = sorted((p for p in candidates if p.name.startswith("rl_state")),
                    key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
                    reverse=True)
    keep = set(states[:keep_newest_state])
    now = time.time()
    removed: list[Path] = []
    freed = 0
    for path in candidates:
        if path in keep:
            continue
        if min_age_minutes > 0:
            try:
                age_minutes = (now - path.stat().st_mtime) / 60.0
            except OSError:
                continue
            if age_minutes < min_age_minutes:
                continue
        try:
            freed += path.stat().st_size
        except OSError:
            pass
        removed.append(path)
        if apply:
            try:
                path.unlink()
            except OSError:
                pass
    return removed, freed


def latest_run(root: str | Path) -> Path | None:
    """The newest run directory under ``root`` that has a ``train.yaml``."""
    runs = [d for d in Path(root).glob("run_*") if (d / "train.yaml").is_file()]
    if not runs:
        return None
    return max(runs, key=lambda d: (d / "train.yaml").stat().st_mtime)


def read_registry(run_dir: str | Path) -> dict[str, Any] | None:
    path = Path(run_dir) / "instances.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def newest_state_file(runs_root: str | Path = DEFAULT_RUNS_ROOT) -> Path | None:
    """A state file from the newest run that still exists, or None.

    Probes used to default to the legacy ``persistentDataPath`` file.  Runs now write
    under ``<run>/state``, so the sensible default is the first live instance's file in
    the newest registry.
    """
    run = latest_run(runs_root)
    if run is None:
        return None
    payload = read_registry(run) or {}
    for entry in payload.get("instances") or []:
        if not isinstance(entry, dict):
            continue
        raw = entry.get("state_source_path")
        if raw and Path(raw).is_file():
            return Path(raw)
    return None


def registry_pids(run_dir: str | Path) -> list[int]:
    payload = read_registry(run_dir) or {}
    pids: list[int] = []
    for entry in payload.get("instances") or []:
        pid = entry.get("pid") if isinstance(entry, dict) else None
        if isinstance(pid, int):
            pids.append(pid)
    return pids


#: Reset settings injected into a generated live run when the template leaves them out.
#: Values match the live boss folders and the documented defaults; a template that sets its
#: own value keeps it (``setdefault``).
RESET_DEFAULTS: dict[str, Any] = {
    "level": 0,
    "first_reset": "restart",
    "on_failure": "raise",
    "timeout_s": 30.0,
    "receiver_timeout_ms": 20000,
}


def ensure_live_reset(
    document: Mapping[str, Any],
    *,
    boss_scene: str | None = None,
    no_reset: bool = False,
) -> tuple[dict[str, Any], str]:
    """Guarantee that a generated live run actually enters a fight on every reset.

    Returns the patched document and a one-line summary for the launcher's output.

    A boss folder written for mock use carries ``reset.enabled: false`` -- correct offline,
    but converted to live it means the game stays wherever the save loaded (``GG_Workshop``)
    and every episode is a workshop episode, with no fight and no boss.  That is a silent
    substitution, so this either fills in a scene (``--boss-scene`` or the template's own
    ``reset.boss_scene``) or raises; ``--no-reset`` is the explicit opt-out for a run that
    really wants to observe the current scene.
    """
    import copy

    patched = copy.deepcopy(dict(document))
    shared = dict(patched.get("shared") or {})
    reset = dict(shared.get("reset") or {})

    if no_reset:
        reset["enabled"] = False
        shared["reset"] = reset
        patched["shared"] = shared
        return patched, "disabled (--no-reset): the game is observed in its current scene"

    scene = boss_scene or reset.get("boss_scene")
    if not scene:
        raise ConfigError(
            "the configuration names no reset.boss_scene, so this live run would never enter "
            "a fight: the save loads into GG_Workshop and every episode is a workshop "
            "episode.  Pass --boss-scene <scene> (for example --boss-scene GG_Hornet_1; "
            "scripts/list_bosses.py prints the valid names), use a template that names one, "
            "or pass --no-reset if observing the current scene is really intended"
        )
    reset["enabled"] = True
    reset["boss_scene"] = str(scene)
    for key, value in RESET_DEFAULTS.items():
        reset.setdefault(key, value)
    shared["reset"] = reset
    patched["shared"] = shared
    return patched, f"{scene} (level {reset['level']}, first_reset {reset['first_reset']})"


def patched_template(document: Mapping[str, Any], run_dir: Path) -> dict[str, Any]:
    """Point this run's checkpoints and metrics at ``run_dir``, keeping everything else."""
    import copy

    patched = copy.deepcopy(dict(document))
    training = patched.get("training")
    if not isinstance(training, Mapping):
        raise ConfigError("the template has no training: block")
    training = dict(training)
    training["checkpoint_dir"] = (run_dir / "checkpoints").as_posix()
    training["metrics_path"] = (run_dir / "metrics.jsonl").as_posix()
    # Only when the template asked for TensorBoard: a template without it must not gain a
    # dependency on the package (the trainer imports TensorBoard only for a non-null path).
    if training.get("tensorboard_dir"):
        training["tensorboard_dir"] = (run_dir / "tensorboard").as_posix()
    # Freeze the training processes for the PPO window.  The registry is this run's own
    # ``instances.json``; it gains the pids after launch, before training starts.
    training.setdefault("freeze_during_update", True)
    if training.get("freeze_during_update"):
        training["freeze_registry"] = (run_dir / "instances.json").as_posix()
    else:
        training.pop("freeze_registry", None)
    patched["training"] = training
    return patched


def write_template(document: Mapping[str, Any], path: Path) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle, sort_keys=False)


def alive(pid: int) -> bool:
    """Whether a process with this pid still exists (tasklist, not os.kill)."""
    if not isinstance(pid, int):
        return False
    try:
        completed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True, check=False,
        )
    except OSError:
        return True  # cannot check; let the caller's other checks decide
    return str(pid) in completed.stdout.split()


def _tail_text(path: Path | None, lines: int = 10) -> list[str]:
    """The last ``lines`` non-empty lines of ``path``, or ``[]`` when it is unreadable."""
    if path is None:
        return []
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [line for line in content if line.strip()][-lines:]


def wait_ready(
    plans: Sequence[InstancePlan],
    pids: Mapping[str, int] | Sequence[int],
    *,
    timeout_s: float,
    poll_s: float = 0.5,
) -> bool:
    """Wait until every instance has written a frame **since this call began**.

    Readiness is measured by the file's modification time, not by size growth.  A recycle
    reuses the state file, and the producer clears it (as it does at a fight boundary or at
    ``state_file_max_bytes``), so a replacement process can legitimately write fewer bytes
    than the file held before it started; only a recent write proves it is running.

    ``pids`` is either the ``{instance_id: pid}`` mapping ``launch()`` returns or a
    sequence in plan order.  Iterating the mapping directly would yield its keys
    (instance ids), which is not a pid -- normalize both shapes here.
    """
    started = time.monotonic()
    if isinstance(pids, Mapping):
        pid_of = {str(key): int(value) for key, value in pids.items()}
    else:
        pid_of = dict(zip([plan.instance_id for plan in plans], pids, strict=True))
    pending = {plan.instance_id: plan for plan in plans}
    threshold = time.time()
    last_check = 0.0
    while pending and time.monotonic() - started < timeout_s:
        if time.monotonic() - last_check >= 5.0:
            last_check = time.monotonic()
            for instance_id in list(pending):
                plan = pending[instance_id]
                pid = pid_of.get(instance_id)
                if pid is not None and not alive(pid):
                    mode = "window" if plan.render else "headless"
                    print(
                        f"[wait]  {instance_id} exited (pid {pid}) before producing frames "
                        f"(render={mode}); see the per-instance diagnostics in "
                        f"{plan.state_directory}",
                        file=sys.stderr,
                    )
                    if plan.player_log_path is not None:
                        print(f"        unity log: {plan.player_log_path}", file=sys.stderr)
                    return False
        for instance_id, plan in list(pending.items()):
            try:
                stat = plan.state_source_path.stat()
            except OSError:
                stat = None
            if stat is not None and stat.st_size > 0 and stat.st_mtime >= threshold:
                elapsed = time.monotonic() - started
                print(
                    f"[ready] {instance_id:<16s} pid={pid_of.get(instance_id)} "
                    f"{plan.action_endpoint:<22s} {plan.state_file_name} "
                    f"{stat.st_size / 1024:,.1f} KB (written {elapsed:.1f}s after launch)"
                )
                pending.pop(instance_id)
        if pending:
            time.sleep(poll_s)
    for instance_id, plan in pending.items():
        mode = "window" if plan.render else "headless"
        print(
            f"[wait]  {instance_id} produced no frames within {timeout_s:.0f}s "
            f"(render={mode}, state file {plan.state_source_path})",
            file=sys.stderr,
        )
        print(
            f"        pids: {plan.config_path.parent.parent / 'instances.json'}; "
            f"diagnostics: {plan.state_directory}",
            file=sys.stderr,
        )
        if plan.player_log_path is not None:
            print(f"        unity log: {plan.player_log_path}", file=sys.stderr)
            for line in _tail_text(plan.player_log_path):
                print(f"        | {line}", file=sys.stderr)
    headless_pending = [i for i, plan in pending.items() if not plan.render]
    if headless_pending:
        print(
            f"[wait]  headless instance(s) {', '.join(headless_pending)} never produced "
            "frames; inspect the logs above, then relaunch with --render all if the game "
            "cannot run under -batchmode",
            file=sys.stderr,
        )
    return not pending


def instances_status(
    run_dir: str | Path,
    *,
    max_age_s: float = 5.0,
) -> tuple[list[str], list[str]]:
    """``(ok lines, problems)`` for the instances recorded in ``instances.json``."""
    run_dir = Path(run_dir)
    payload = read_registry(run_dir)
    if payload is None:
        return [], [f"cannot read {run_dir / 'instances.json'}"]
    entries = payload.get("instances") or []
    if not entries:
        return [], [f"{run_dir / 'instances.json'} lists no instances"]

    ok: list[str] = []
    problems: list[str] = []
    now = time.time()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        instance_id = entry.get("instance_id") or "?"
        pid = entry.get("pid")
        state = Path(entry.get("state_source_path") or "")
        if not isinstance(pid, int):
            problems.append(
                f"{instance_id}: instances.json has no numeric pid ({pid!r}); this run was "
                "written by an older launch script -- start a new run with live_launch.py"
            )
            continue
        if not alive(pid):
            problems.append(f"{instance_id}: game process is not running (pid {pid})")
            continue
        try:
            # File timestamps can sit marginally ahead of time.time() on Windows.
            age = max(0.0, now - state.stat().st_mtime)
        except OSError:
            problems.append(f"{instance_id}: no state file at {state}")
            continue
        if age > max_age_s:
            problems.append(
                f"{instance_id}: state file is {age:.1f}s old "
                f"(threshold {max_age_s:.1f}s) -- is the game paused or on the menu?"
            )
            continue
        ok.append(
            f"{instance_id}: pid {pid}, {entry.get('action_endpoint')}, "
            f"frames {age:.1f}s old"
        )
    return ok, problems


def run_training(
    config_path: str | Path,
    rollouts: int | None,
    resume: str | Path | None = None,
) -> int:
    """Run ``training.cli train`` with this interpreter; return its exit code.

    ``rollouts`` is the **absolute** rollout target for the run (the CLI's
    ``--rollouts`` semantics), and ``resume`` names the checkpoint to continue from.
    Chunked training uses both: each chunk resumes at the previous chunk's final
    checkpoint and stops at the next multiple of the chunk size.
    """
    command = [sys.executable, "-m", "training.cli", "train", "--config", str(config_path)]
    if rollouts is not None:
        command += ["--rollouts", str(rollouts)]
    if resume is not None:
        command += ["--resume", str(resume)]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    print(f"[train]  {' '.join(command)}", flush=True)
    try:
        return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
    except KeyboardInterrupt:
        print("\n[train]  interrupted; closing the training session", file=sys.stderr)
        return 130


def summarize(
    run_dir: str | Path,
    code: int,
    *,
    metrics_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    tensorboard_dir: str | Path | None = None,
) -> None:
    run_dir = Path(run_dir)
    metrics = Path(metrics_path) if metrics_path is not None else run_dir / "metrics.jsonl"
    checkpoints_dir = (
        Path(checkpoint_dir) if checkpoint_dir is not None else run_dir / "checkpoints"
    )
    rows = sum(1 for _ in metrics.open(encoding="utf-8")) if metrics.is_file() else 0
    checkpoints = sorted(checkpoints_dir.glob("*.npz")) if checkpoints_dir.is_dir() else []
    latest = checkpoints[-1].name if checkpoints else "none"
    print(f"[done]   exit={code} metrics_rows={rows} latest_checkpoint={latest}")
    if tensorboard_dir is not None:
        print(f"[tb]     tensorboard --logdir \"{Path(tensorboard_dir)}\"")


def _main_window_handles(pids: Sequence[int]) -> dict[int, int]:
    """``{pid: MainWindowHandle}`` for the pids PowerShell can still see.

    A local variable named ``$procId`` is used on purpose: ``$PID`` is reserved by
    PowerShell, and the check must not be case-sensitive.
    """
    ids = ",".join(str(pid) for pid in pids)
    script = (
        "foreach ($procId in @(" + ids + ")) {"
        " $p = Get-Process -Id $procId -ErrorAction SilentlyContinue;"
        " if ($null -eq $p) { Write-Output (\"$procId gone\"); continue };"
        " Write-Output (\"{0} {1}\" -f $p.Id, $p.MainWindowHandle)"
        " }"
    )
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:  # pragma: no cover - powershell is present on Windows
        return {}
    handles: dict[int, int] = {}
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[1] == "gone":
            continue
        try:
            handles[int(parts[0])] = int(parts[1])
        except ValueError:
            continue
    return handles


def _close_main_window(pid: int) -> bool:
    """Ask one window to close; ``False`` when it has none or ignores the request."""
    script = (
        f"$p = Get-Process -Id {pid} -ErrorAction SilentlyContinue;"
        " if ($null -eq $p) { Write-Output 'false' }"
        " else { try { Write-Output ($p.CloseMainWindow()) }"
        " catch { Write-Output 'false' } }"
    )
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:  # pragma: no cover
        return False
    return completed.stdout.strip().lower() == "true"


def _force_kill(pid: int) -> None:
    subprocess.run(
        ["taskkill", "/PID", str(pid), "/T", "/F"],
        check=False,
        capture_output=True,
    )


def wait_pids_gone(
    pids: Sequence[int],
    *,
    timeout_s: float = 30.0,
    poll_s: float = 0.5,
) -> list[int]:
    """Wait for every pid to exit; return the pids still alive at the deadline."""
    remaining = {int(pid) for pid in pids if isinstance(pid, int)}
    deadline = time.monotonic() + timeout_s
    while remaining and time.monotonic() < deadline:
        remaining = {pid for pid in remaining if alive(pid)}
        if remaining:
            time.sleep(poll_s)
    return sorted(remaining)


def force_kill_pids(pids: Sequence[int]) -> None:
    """Force-terminate each pid and its process tree.  No window is asked to close."""
    for pid in pids:
        if isinstance(pid, int):
            _force_kill(pid)


def close_games(pids: Sequence[int]) -> dict[str, list[int]]:
    """Close visible windows gracefully and force-kill windowless (headless) processes.

    ``CloseMainWindow()`` can never reach a ``-batchmode -nographics`` process: it has no
    main window.  The window handle is therefore what tells the two apart, without
    reading the registry -- ``--config`` runs have none.  A visible process that ignores
    the request is reported, not killed: Hollow Knight saves on quit, and a force-kill
    while it is closing could damage the shared save slot.
    """
    outcome: dict[str, list[int]] = {
        "closed": [],
        "killed": [],
        "stubborn": [],
        "gone": [],
    }
    if not pids:
        return outcome

    handles = _main_window_handles(pids)
    for pid in pids:
        if pid not in handles:
            outcome["gone"].append(pid)
            continue
        if handles[pid] != 0:
            if _close_main_window(pid):
                outcome["closed"].append(pid)
            else:
                outcome["stubborn"].append(pid)
            continue
        _force_kill(pid)
        outcome["killed"].append(pid)
    return outcome
