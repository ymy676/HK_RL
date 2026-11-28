#!/usr/bin/env python
"""Launch several isolated live Hollow Knight instances on one Windows host.

Two game processes share one installation and one Mods directory.  Three things must be
per-process for them to be isolated:

* the state file the producer writes (``rl_state_<instance>.jsonl``),
* the TCP endpoint the receiver listens on,
* the instance id stamped into every action command.

Both mods read one **per-process** JSON file whose path is selected by the
``HKRL_INSTANCE_CONFIG`` environment variable.  This script writes those files, validates
that ids/paths/ports are unique, optionally writes a matching Python training configuration,
and launches each game process with its own environment.

Usage::

    # just generate and validate (no game launch)
    python scripts/launch_live_instances.py --instances 2 --no-launch

    # generate the mod configs and a training config from a boss folder, then launch
    python scripts/launch_live_instances.py --boss absolute_radiance --instances 2 \
        --game-exe "E:\\Games\\Hollow Knight V 1.5.78.11833\\hollow_knight\\" \
                   "Hollow Knight\\Hollow Knight.exe" \
        --base-port 18001 --run-dir runs/live

    # train against the generated per-instance state files and endpoints
    python -m training.cli train --config runs/live/train.yaml

The state directory defaults to ``<run-dir>/state`` and is written into each process's
config as ``state_directory``; the producer and receiver then write there instead of into
the game's ``persistentDataPath``.  ``--state-dir`` overrides it (pass the game's
persistentDataPath to restore the old layout).  Nothing user-specific is hard-coded.

The rendered window is the run's evaluation instance when there is a second process to
train on (the default for ``--instances`` 2 and up): it fights continuously with the
deterministic policy, resetting whenever a fight ends, never contributes a transition to the
rollout, and is neither reset nor paused by the training update.  Pass ``--eval-instances 0``
to train on every process, window included.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hk_rl_env.config import (  # noqa: E402
    ConfigError,
    load_boss_document,
    state_directory,
)

__all__ = [
    "ENV_VAR",
    "HEADLESS_ARGUMENTS",
    "InstancePlan",
    "build_plans",
    "default_eval_instances",
    "assign_instance_roles",
    "validate_plans",
    "write_plans",
    "write_training_config",
    "check_ports",
    "instance_launch_roots",
    "ensure_junction",
    "unity_arguments",
    "instance_command",
    "launch",
    "plans_from_registry",
    "relaunch",
    "main",
]

#: The one environment variable each game process uses to select its configuration.
#: Both HKRLEnvV2 (state file) and HKRLReceiver (endpoint/id) read this file.
ENV_VAR = "HKRL_INSTANCE_CONFIG"

#: Fallback directory override both mods read when the config omits ``state_directory``.
STATE_DIR_VAR = "HKRL_STATE_DIR"

#: The shared per-instance file is read by both mods; each ignores the other's keys.
MOD_CONFIG_KEYS = (
    "instance_id",
    "state_file_name",
    "discovery_file_name",
    "diagnostics_file_name",
    "receiver_diagnostics_file_name",
    "clear_state_on_fight_end",
    "state_file_max_bytes",
    "emit_terrain",
    "host",
    "port",
    "enabled",
    "statue_catalog_file_name",
    "time_scale",
)

#: The Unity arguments that make a process truly headless.  ``-nographics`` is only
#: meaningful together with ``-batchmode``; on its own it is ignored.
HEADLESS_ARGUMENTS = ("-batchmode", "-nographics")


def unity_arguments(*, render: bool, log_file: str | Path | None = None) -> list[str]:
    """The Unity command line for one instance.

    A rendered instance gets no arguments beyond the optional log file.  A headless one
    starts in batch mode with no graphics device -- the only combination that stops it
    from drawing and from creating a window -- and always names its own player log, since
    Unity's output log is otherwise unavailable in that mode.
    """
    arguments: list[str] = []
    if not render:
        arguments.extend(HEADLESS_ARGUMENTS)
    if log_file is not None:
        arguments.extend(["-logFile", str(log_file)])
    return arguments


def instance_command(
    executable: str | Path, *, render: bool, log_file: str | Path | None = None
) -> list[str]:
    """``[exe, *unity_arguments(...)]``, ready for ``subprocess.Popen``."""
    return [str(executable), *unity_arguments(render=render, log_file=log_file)]


@dataclass(frozen=True)
class InstancePlan:
    """One game process's identity and the two paths/endpoints it owns."""

    instance_id: str
    state_file_name: str
    discovery_file_name: str
    diagnostics_file_name: str
    receiver_diagnostics_file_name: str
    statue_catalog_file_name: str
    host: str
    port: int
    config_path: Path
    state_source_path: Path
    save_slot: int | None = None
    auto_load_save: bool = False
    clear_state_on_fight_end: bool = True
    state_file_max_bytes: int = 0
    #: Whether the producer writes the ``terrain`` array.  False when the model has no
    #: terrain encoder, or for a timing experiment that wants the smaller records.
    emit_terrain: bool = True
    #: False for a ``-batchmode -nographics`` instance.  The first instance is rendered
    #: by default; the rest exist only to produce state and consume actions.
    render: bool = True
    #: Per-instance Unity player log for a headless instance, under ``<run>/logs``.
    player_log_path: Path | None = None
    #: ``Time.timeScale`` the receiver holds while this process is in gameplay.  1 for a
    #: rendered instance (a window is meant to be watchable); the headless ones get the
    #: launcher's ``--time-scale``.  The observer samples on game time but stamps frames on
    #: the unscaled real clock, so the training config's ``episode.game_speed`` must carry
    #: the same number -- ``build_plans`` and ``write_training_config`` take it from this
    #: one field.
    time_scale: float = 1.0

    @property
    def action_endpoint(self) -> str:
        return f"{self.host}:{self.port}"

    @property
    def state_directory(self) -> Path:
        """The directory this process's state, discovery and diagnostics files go to.

        It is the parent of :attr:`state_source_path` -- the one path the Python reader
        tails -- so the mod config and the training config cannot disagree about it.
        """
        return self.state_source_path.parent

    def as_mod_config(self) -> dict[str, Any]:
        """The JSON both mods read for this process."""
        config: dict[str, Any] = {
            "instance_id": self.instance_id,
            "state_file_name": self.state_file_name,
            "state_directory": str(self.state_directory.resolve()),
            "discovery_file_name": self.discovery_file_name,
            "diagnostics_file_name": self.diagnostics_file_name,
            "receiver_diagnostics_file_name": self.receiver_diagnostics_file_name,
            "host": self.host,
            "port": int(self.port),
            "enabled": True,
            "statue_catalog_file_name": self.statue_catalog_file_name,
            "clear_state_on_fight_end": bool(self.clear_state_on_fight_end),
            "state_file_max_bytes": int(self.state_file_max_bytes),
            "emit_terrain": bool(self.emit_terrain),
            "time_scale": float(self.time_scale),
        }
        if self.auto_load_save and self.save_slot is not None:
            config["save_slot"] = int(self.save_slot)
            config["auto_load_save"] = True
        return config

    def as_registry_record(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "state_source_path": str(self.state_source_path),
            "state_directory": str(self.state_directory.resolve()),
            "action_endpoint": self.action_endpoint,
            "config_path": str(self.config_path),
            "state_file_name": self.state_file_name,
            "discovery_file_name": self.discovery_file_name,
            "diagnostics_file_name": self.diagnostics_file_name,
            "receiver_diagnostics_file_name": self.receiver_diagnostics_file_name,
            "statue_catalog_file_name": self.statue_catalog_file_name,
            "host": self.host,
            "port": int(self.port),
            "save_slot": self.save_slot,
            "auto_load_save": self.auto_load_save,
            "clear_state_on_fight_end": self.clear_state_on_fight_end,
            "state_file_max_bytes": self.state_file_max_bytes,
            "emit_terrain": self.emit_terrain,
            "render": self.render,
            "unity_log_path": str(self.player_log_path) if self.player_log_path else None,
            "time_scale": float(self.time_scale),
        }


def _validate_bare_name(value: str, field: str) -> None:
    name = Path(value)
    if not value or name.name != value or name.is_absolute():
        raise ConfigError(f"{field} must be a bare file name, got {value!r}")


def detect_save_slot(state_dir: str | Path) -> int | None:
    """The newest in-use Hollow Knight save slot, or None.

    Hollow Knight's desktop platform maps slot 0 to ``user.dat`` and slots 1..4 to
    ``user1.dat``..``user4.dat`` (``DesktopPlatform.GetSaveSlotFileName``).  The menu's
    Continue uses one of these; picking the newest primary file is the least surprising
    default for a training process.  Version-suffixed migration copies (``user1_1.5.12620.dat``)
    are not read by the platform and are ignored.
    """
    directory = Path(state_dir)
    best: tuple[float, int] | None = None
    for slot in range(5):
        name = "user.dat" if slot == 0 else f"user{slot}.dat"
        path = directory / name
        try:
            if not path.is_file():
                continue
            modified = path.stat().st_mtime
        except OSError:
            continue
        if best is None or modified > best[0]:
            best = (modified, slot)
    return None if best is None else best[1]



def build_plans(
    *,
    count: int,
    run_dir: str | Path,
    base_port: int = 18001,
    id_prefix: str = "instance_",
    id_width: int = 3,
    start_index: int = 1,
    host: str = "127.0.0.1",
    state_prefix: str = "rl_state_",
    state_dir: str | Path | None = None,
    save_dir: str | Path | None = None,
    save_slot: int | None = None,
    auto_load_save: bool = True,
    clear_on_fight_end: bool = True,
    state_file_max_bytes: int = 64 * 1024 * 1024,
    emit_terrain: bool = True,
    render: str = "first",
    time_scale: float = 3.0,
) -> list[InstancePlan]:
    """Build ``count`` distinct plans.

    The defaults produce ``instance_001``..``instance_00N``, state files under
    ``<run_dir>/state``, and ports ``base_port``..``base_port+N-1``.

    ``state_dir`` is where the game writes and the reader tails; ``save_dir`` is where the
    game's own ``user*.dat`` save files live (used only to pick a slot).  They are separate
    on purpose: training output no longer shares a directory with the save files.
    """
    if count < 1:
        raise ConfigError("instances must be >= 1")
    if base_port < 1 or base_port + count - 1 > 65535:
        raise ConfigError(f"port range {base_port}..{base_port + count - 1} is not 1..65535")
    if id_width < 1:
        raise ConfigError("id_width must be >= 1")

    run_dir = Path(run_dir)
    directory = (Path(state_dir) if state_dir is not None
                 else run_dir / "state").resolve()
    save_directory = Path(save_dir) if save_dir is not None else state_directory()
    config_dir = run_dir / "instances"

    if save_slot is not None and not (0 <= save_slot <= 4):
        raise ConfigError(f"save_slot must be 0..4, got {save_slot}")
    if state_file_max_bytes < 0:
        raise ConfigError("state_file_max_bytes must be >= 0")
    if render not in ("first", "all", "none"):
        raise ConfigError(f"render must be first, all or none, got {render!r}")
    if not (time_scale > 0):
        raise ConfigError(f"time_scale must be > 0, got {time_scale!r}")
    if auto_load_save and save_slot is None:
        save_slot = detect_save_slot(save_directory)
    load_save = bool(auto_load_save and save_slot is not None)

    plans: list[InstancePlan] = []
    for offset in range(count):
        index = start_index + offset
        instance_id = f"{id_prefix}{index:0{id_width}d}"
        state_file_name = f"{state_prefix}{instance_id}.jsonl"
        _validate_bare_name(state_file_name, "state_file_name")
        rendered = render == "all" or (render == "first" and offset == 0)
        plan = InstancePlan(
            instance_id=instance_id,
            state_file_name=state_file_name,
            discovery_file_name=f"rl_discovery_{instance_id}.log",
            diagnostics_file_name=f"hk_rl_diagnostics_{instance_id}.log",
            receiver_diagnostics_file_name=f"hk_rl_receiver_diag_{instance_id}.log",
            statue_catalog_file_name=f"hk_rl_statues_{instance_id}.json",
            host=host,
            port=base_port + offset,
            config_path=config_dir / f"{instance_id}.json",
            state_source_path=directory / state_file_name,
            save_slot=save_slot,
            auto_load_save=load_save,
            clear_state_on_fight_end=clear_on_fight_end,
            state_file_max_bytes=state_file_max_bytes,
            emit_terrain=emit_terrain,
            render=rendered,
            player_log_path=None if rendered else run_dir / "logs" / f"{instance_id}.log",
            # A rendered instance is meant to be watched, so it stays real time.  The
            # speed-up is for the processes nobody looks at.
            time_scale=1.0 if rendered else float(time_scale),
        )
        plans.append(plan)

    validate_plans(plans)
    return plans


def validate_plans(plans: Sequence[InstancePlan]) -> None:
    """Reject anything that would make two processes share a resource."""
    if not plans:
        raise ConfigError("no instances to launch")

    def unique(values: Sequence[Any], what: str) -> None:
        seen: set[Any] = set()
        for value in values:
            key = str(Path(value).resolve()) if isinstance(value, Path) else value
            if key in seen:
                raise ConfigError(f"duplicate {what}: {value!r}")
            seen.add(key)

    unique([p.instance_id for p in plans], "instance_id")
    unique([p.port for p in plans], "TCP port")
    unique([p.state_source_path for p in plans], "state_source_path")
    unique([p.config_path for p in plans], "per-instance config path")
    unique([p.statue_catalog_file_name for p in plans], "statue catalogue file")
    unique([p.discovery_file_name for p in plans], "discovery file")
    unique([p.diagnostics_file_name for p in plans], "diagnostics file")
    unique([p.receiver_diagnostics_file_name for p in plans], "receiver diagnostics file")
    unique(
        [p.player_log_path for p in plans if p.player_log_path is not None],
        "Unity player log",
    )

    for plan in plans:
        if not plan.instance_id:
            raise ConfigError("instance_id must be non-empty")
        if not (1 <= plan.port <= 65535):
            raise ConfigError(f"{plan.instance_id}: port {plan.port} is not 1..65535")
        if not plan.host:
            raise ConfigError(f"{plan.instance_id}: host must be non-empty")
        if plan.save_slot is not None and not (0 <= plan.save_slot <= 4):
            raise ConfigError(f"{plan.instance_id}: save_slot must be 0..4")
        if plan.auto_load_save and plan.save_slot is None:
            raise ConfigError(
                f"{plan.instance_id}: auto_load_save is set but no save slot was found")
        if plan.state_file_max_bytes < 0:
            raise ConfigError(f"{plan.instance_id}: state_file_max_bytes must be >= 0")
        if not (plan.time_scale > 0):
            raise ConfigError(f"{plan.instance_id}: time_scale must be > 0")
        _validate_bare_name(plan.state_file_name, "state_file_name")
        _validate_bare_name(plan.discovery_file_name, "discovery_file_name")
        _validate_bare_name(plan.diagnostics_file_name, "diagnostics_file_name")
        _validate_bare_name(plan.receiver_diagnostics_file_name,
                            "receiver_diagnostics_file_name")
        _validate_bare_name(plan.statue_catalog_file_name, "statue_catalog_file_name")


def check_ports(plans: Sequence[InstancePlan]) -> list[str]:
    """Return one message per port that cannot be bound right now.

    ``SO_REUSEADDR`` is deliberately not set: on Windows it would let this probe succeed on
    a port another process is already listening on, defeating the check.
    """
    problems: list[str] = []
    for plan in plans:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind((plan.host, plan.port))
        except OSError as exc:
            problems.append(
                f"{plan.instance_id}: cannot bind {plan.host}:{plan.port} "
                f"({exc.strerror or exc})"
            )
        finally:
            sock.close()
    return problems


def write_plans(plans: Sequence[InstancePlan]) -> Path:
    """Write each process's config JSON (idempotent) and the registry.

    Returns the registry path.  The registry is written again by :func:`launch` with pids.
    """
    if not plans:
        raise ConfigError("no instances to write")
    for directory in {p.player_log_path.parent for p in plans if p.player_log_path}:
        directory.mkdir(parents=True, exist_ok=True)
    for plan in plans:
        plan.config_path.parent.mkdir(parents=True, exist_ok=True)
        plan.state_source_path.parent.mkdir(parents=True, exist_ok=True)
        with open(plan.config_path, "w", encoding="utf-8") as handle:
            json.dump(plan.as_mod_config(), handle, indent=2)
            handle.write("\n")
    return _write_registry(plans, pids={})


def _write_registry(plans: Sequence[InstancePlan], *, pids: Mapping[str, int]) -> Path:
    run_dir = plans[0].config_path.parent.parent
    registry_path = run_dir / "instances.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment_variable": ENV_VAR,
        "instances": [
            {**plan.as_registry_record(), "pid": pids.get(plan.instance_id)}
            for plan in plans
        ],
    }
    with open(registry_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return registry_path


def _load_template(*, boss: str | None, template: str | Path | None) -> Mapping[str, Any]:
    if boss:
        document, _path = load_boss_document(boss)
        return document
    if template:
        import yaml

        with open(template, "r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
        if not isinstance(document, Mapping):
            raise ConfigError(f"{template}: top level must be a mapping")
        return document
    raise ConfigError("a training configuration needs --boss NAME or --template PATH")


def default_eval_instances(instances: int) -> int:
    """How many instances are evaluation instances unless the caller says otherwise.

    The rendered window is the one a human watches, so it is the eval instance: a run with
    two or more processes puts the window on evaluation and leaves the rest training.  A
    single process cannot do both -- evaluation needs a training instance to exist -- so it
    stays a training instance and evaluation is off.
    """
    if instances < 1:
        raise ConfigError(f"instances must be >= 1, got {instances}")
    return 1 if instances >= 2 else 0


def assign_instance_roles(
    plans: Sequence[InstancePlan], eval_instances: int
) -> dict[str, str]:
    """Map every plan to ``train`` or ``eval``, taking eval instances from the window first.

    The rendered instance is the one that actually shows the boss fight, so when evaluation
    is requested it is the eval instance: driven with the deterministic policy, never
    collected into a rollout, and never reset by a training episode.  Only if more eval
    instances are asked for than there are windows do the remaining ones come from the
    headless processes, in plan order.
    """
    if eval_instances < 0 or eval_instances > len(plans):
        raise ConfigError("eval_instances must be between 0 and the instance count")
    if eval_instances == len(plans):
        raise ConfigError(
            "eval_instances would leave no training instance; the rendered window is "
            "chosen for evaluation first, so launch at least one more instance than the "
            "number of eval instances"
        )
    order = [plan.instance_id for plan in plans if plan.render]
    order += [plan.instance_id for plan in plans if not plan.render]
    eval_ids = set(order[:eval_instances])
    return {
        plan.instance_id: ("eval" if plan.instance_id in eval_ids else "train")
        for plan in plans
    }


def write_training_config(
    plans: Sequence[InstancePlan],
    document: Mapping[str, Any],
    output: str | Path,
    *,
    eval_instances: int = 0,
) -> Path:
    """Clone a template's first instance into one live instance per plan.

    The observation contract, model, PPO/sampling settings and reward configuration come
    from the template unchanged.  Only what must be per-process is replaced: the id, the
    live mode, the state file and the action endpoint.  Evaluation instances are taken from
    the rendered window first (see :func:`assign_instance_roles`), so the visible fight is
    the deterministic one that never enters the rollout buffer.  A rendered eval instance is
    written with ``eval.continuous: true``: it keeps fighting, resetting when a fight ends,
    instead of pausing between passes.
    """
    validate_plans(plans)
    raw_instances = document.get("instances")
    if not raw_instances:
        raise ConfigError("template has no 'instances' list")
    training = document.get("training")
    if not isinstance(training, Mapping):
        raise ConfigError("template has no 'training' block")

    base = raw_instances[0]
    generated: list[dict[str, Any]] = []
    for plan in plans:
        instance = copy.deepcopy(base)
        instance["instance_id"] = plan.instance_id
        instance["mode"] = "live"
        instance["state_source_path"] = str(plan.state_source_path)
        instance["action_transport"] = "socket"
        instance["action_endpoint"] = plan.action_endpoint
        instance["seed"] = None
        # A mock template's options do not apply to a live process; keeping them would be
        # misleading, and options are not part of the live contract this script sets.
        instance.pop("options", None)
        if plan.time_scale != 1.0:
            # ``decisions_per_second`` is per game second; the receiver holds
            # ``Time.timeScale`` at the same number, so the environment must divide its
            # schedule by it or the policy would decide a third as often per unit of fight.
            instance["episode"] = {
                **(instance.get("episode") or {}),
                "game_speed": float(plan.time_scale),
            }
        generated.append(instance)

    roles = assign_instance_roles(plans, eval_instances)

    output_document = copy.deepcopy(dict(document))
    output_document["instances"] = generated
    training_copy = copy.deepcopy(dict(training))
    training_copy["instance_roles"] = roles
    eval_block = dict(training_copy.get("eval") or {})
    eval_block["enabled"] = eval_instances > 0
    if eval_instances == 0:
        # ``save_best`` requires an enabled evaluation; a template that enabled it must not
        # leave the generated run in a configuration the loader rejects.
        eval_block["save_best"] = False
    elif any(p.render and roles[p.instance_id] == "eval" for p in plans):
        # The window a person watches keeps fighting: continuous eval drives it independently
        # of the update cadence, resets only when a fight ends, and is never paused by an
        # update.  A headless eval instance keeps the template's pass-based evaluation.
        eval_block["continuous"] = True
    training_copy["eval"] = eval_block
    output_document["training"] = training_copy

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    import yaml

    with open(output, "w", encoding="utf-8") as handle:
        yaml.safe_dump(output_document, handle, sort_keys=False)
    return output


def instance_launch_roots(
    plans: Sequence[InstancePlan],
    game_exe: str | Path,
    run_dir: str | Path,
    *,
    use_junctions: bool = True,
) -> list[Path]:
    """The directory each process is launched from.

    Unity's player enforces one instance per executable path (the ``-SingleInstanceMutex-``
    check in ``UnityPlayer.dll``), so a second launch of the same exe path exits before any
    mod loads.  A Windows directory junction gives each additional process its own launch
    path while sharing the installation.  ``persistentDataPath`` is unchanged, which is why
    the per-instance state file names remain essential.
    """
    exe = Path(game_exe)
    game_root = exe.resolve().parent
    roots: list[Path] = []
    for index, plan in enumerate(plans):
        if index == 0 or not use_junctions:
            roots.append(game_root)
        else:
            # Do NOT resolve: resolving an existing junction returns its target, which
            # would launch both processes from the same path and re-trigger Unity's
            # single-instance check.
            roots.append(Path(os.path.abspath(Path(run_dir) / "roots" / plan.instance_id)))
    return roots


def ensure_junction(link: Path, target: Path) -> None:
    """Create a directory junction if it is absent; never replace an existing one."""
    if os.name != "nt":
        raise ConfigError("per-instance launch roots require Windows directory junctions")
    target = target.resolve()
    if link.exists() or link.is_symlink():
        try:
            actual = link.resolve()
        except OSError as exc:
            raise ConfigError(f"cannot resolve existing junction {link}: {exc}") from exc
        if actual == target:
            return
        raise ConfigError(
            f"{link} already exists and points at {actual}, not {target}; refusing to "
            "replace it.  Remove it yourself if it is yours."
        )
    link.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise ConfigError(
            f"could not create junction {link} -> {target}: "
            f"{(completed.stderr or completed.stdout).strip()}"
        )


#: The keys the game reads before its first scene.  Written once per installation, before
#: any instance starts, so ``Language``'s static constructor never has to create the file.
#: Each instance is launched from a junction onto the same installation, so this file is
#: shared; the receiver mod's ConfigSaveHook stops the game from rewriting it afterwards
#: (concurrent writes were crashing the scene load when several instances reset together).
GAME_CONFIG_TEMPLATE = """[Localization]
Language=EN
[VideoSettings]
FrameRateCap=400
[Accessibility]
CameraShakeMultiplier=1.0
ControllerRumbleMultiplier=1.0
"""


def ensure_game_config(game_exe: str | Path) -> Path | None:
    """Create ``Hollow Knight_Data/Config.ini`` once if the installation has none.

    An existing file is left untouched: the game's own settings are the user's.  Returns
    the path it wrote, or ``None`` when the file already existed.
    """
    path = Path(game_exe).resolve().parent / "Hollow Knight_Data" / "Config.ini"
    if path.exists():
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(GAME_CONFIG_TEMPLATE, encoding="utf-8")
    return path


#: Delay between successive game launches.  Every instance shares one installation (and the
#: same LocalLow profile), and ``ConfigManager``'s startup language save rewrites
#: ``AppConfig.ini``; ``Language``'s static constructor runs that save before the Modding API
#: can install a hook.  Launching ten processes at once makes those writes collide, and the
#: instance that loses the race keeps a broken ``Language`` type for its whole life -- it can
#: never load a fight again, which silently drops it from training.  A short stagger keeps
#: the startup writes apart (one write is a few milliseconds; the boot times differ by
#: seconds, so the stagger only has to break the simultaneous start).
LAUNCH_STAGGER_S = 1.5


def launch(
    plans: Sequence[InstancePlan],
    game_exe: str | Path,
    *,
    run_dir: str | Path = "runs/live",
    use_junctions: bool = True,
    wait: bool = False,
    stagger_s: float = LAUNCH_STAGGER_S,
) -> dict[str, int]:
    """Start one game process per plan, each with its own ``HKRL_INSTANCE_CONFIG``.

    Returns ``{instance_id: pid}``.  If one launch fails, processes already started by this
    call are terminated again: a half-configured set would be worse than none.
    """
    exe = Path(game_exe)
    if not exe.is_file():
        raise ConfigError(f"game executable not found: {exe}")
    written = ensure_game_config(exe)
    if written is not None:
        print(f"[setup]  wrote {written} (language configuration, once per installation)")

    roots = instance_launch_roots(plans, exe, run_dir, use_junctions=use_junctions)
    for index, root in enumerate(roots):
        if index > 0 and use_junctions:
            ensure_junction(root, exe.resolve().parent)

    pids: dict[str, int] = {}
    processes: list[subprocess.Popen] = []
    try:
        for plan, root in zip(plans, roots, strict=True):
            launched_exe = root / exe.name
            env = os.environ.copy()
            env[ENV_VAR] = str(plan.config_path.resolve())
            # Belt and braces: both mods also honour this when a config omits the key.
            env[STATE_DIR_VAR] = str(plan.state_directory.resolve())
            log_file = None
            if plan.player_log_path is not None:
                plan.player_log_path.parent.mkdir(parents=True, exist_ok=True)
                # Unity resolves -logFile relative to the child's cwd, which is the
                # junction root for every instance after the first.
                log_file = plan.player_log_path.resolve()
            process = subprocess.Popen(
                instance_command(launched_exe, render=plan.render, log_file=log_file),
                cwd=str(root),
                env=env,
                close_fds=True,
            )
            pids[plan.instance_id] = int(process.pid)
            processes.append(process)
            if stagger_s > 0.0 and len(processes) < len(plans):
                # See LAUNCH_STAGGER_S: the startup language save is a shared-file write.
                time.sleep(stagger_s)
            mode = "window" if plan.render else f"headless ({log_file})"
            print(f"  launched {plan.instance_id}: pid={process.pid} mode={mode} "
                  f"time_scale={plan.time_scale:g} root={root} config={plan.config_path}")
    except Exception:
        for pid in pids.values():
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    check=False,
                    capture_output=True,
                )
            except Exception:
                pass
        raise

    if wait:
        for plan, process in zip(plans, processes, strict=True):
            code = process.wait()
            print(f"  {plan.instance_id}: pid={process.pid} exited with {code}")
    return pids


def plans_from_registry(run_dir: str | Path) -> list[InstancePlan]:
    """Rebuild the plans a run was launched with, from ``<run>/instances.json``.

    A run directory records everything a relaunch needs: per-instance config path, state
    file, endpoint, render mode and Unity log.  The executable is not recorded -- it is the
    host's install -- so :func:`relaunch` takes it from the caller.
    """
    path = Path(run_dir) / "instances.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    entries = payload.get("instances") if isinstance(payload, Mapping) else None
    if not isinstance(entries, list) or not entries:
        raise ConfigError(f"{path} lists no instances")
    plans: list[InstancePlan] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ConfigError(f"{path}: instances[{index}] is not an object")
        try:
            unity_log = entry.get("unity_log_path")
            plans.append(
                InstancePlan(
                    instance_id=str(entry["instance_id"]),
                    state_file_name=str(entry["state_file_name"]),
                    # Older registries predate this field; the launcher's naming makes it
                    # derivable, and a relaunch never rewrites the mod config anyway.
                    discovery_file_name=str(
                        entry.get("discovery_file_name")
                        or f"rl_discovery_{entry['instance_id']}.log"
                    ),
                    diagnostics_file_name=str(entry["diagnostics_file_name"]),
                    receiver_diagnostics_file_name=str(
                        entry["receiver_diagnostics_file_name"]
                    ),
                    statue_catalog_file_name=str(entry["statue_catalog_file_name"]),
                    host=str(entry["host"]),
                    port=int(entry["port"]),
                    config_path=Path(entry["config_path"]),
                    state_source_path=Path(entry["state_source_path"]),
                    save_slot=None if entry.get("save_slot") is None else int(entry["save_slot"]),
                    auto_load_save=bool(entry.get("auto_load_save", False)),
                    clear_state_on_fight_end=bool(
                        entry.get("clear_state_on_fight_end", True)
                    ),
                    state_file_max_bytes=int(entry.get("state_file_max_bytes", 0)),
                    # Preserve the terrain switch a run was launched with.  The mod reads it
                    # from the per-instance config (which a relaunch reuses), but the
                    # registry is rewritten from these plans, so dropping it here would make
                    # the record disagree with the process on the next recycle.
                    emit_terrain=bool(entry.get("emit_terrain", True)),
                    render=bool(entry.get("render", True)),
                    player_log_path=Path(unity_log) if unity_log else None,
                    time_scale=float(entry.get("time_scale", 1.0)),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"{path}: instances[{index}] is incomplete: {exc}") from exc
    validate_plans(plans)
    return plans


def relaunch(
    plans: Sequence[InstancePlan],
    game_exe: str | Path,
    *,
    run_dir: str | Path,
    use_junctions: bool = True,
    only: Sequence[str] | None = None,
) -> dict[str, int]:
    """Start fresh processes for an existing run and update its pid registry.

    Used to recycle a long run: the per-instance configs, state files, endpoints and
    junctions are reused, so only the game processes change.  The registry is rewritten
    with the new pids because the trainer's freezer reads it.

    ``only`` relaunches just those instance ids (a retry after one process exited at
    launch) and keeps the other instances' recorded pids; the registry always describes
    every plan, never only the subset that was restarted.
    """
    selected = (
        list(plans)
        if only is None
        else [plan for plan in plans if plan.instance_id in set(only)]
    )
    if not selected:
        return {}
    existing: dict[str, int] = {}
    try:
        payload = json.loads(
            (Path(run_dir) / "instances.json").read_text(encoding="utf-8")
        )
        existing = {
            str(entry["instance_id"]): int(entry["pid"])
            for entry in payload.get("instances") or []
            if isinstance(entry, dict) and isinstance(entry.get("pid"), int)
        }
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        existing = {}
    pids = launch(selected, game_exe, run_dir=run_dir, use_junctions=use_junctions)
    merged = dict(existing)
    merged.update(pids)
    _write_registry(plans, pids=merged)
    return pids


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="launch_live_instances",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--instances", type=int, default=2,
                        help="how many game processes to configure (default: 2)")
    parser.add_argument("--instance-prefix", default="instance_",
                        help="instance id prefix (default: instance_)")
    parser.add_argument("--instance-width", type=int, default=3,
                        help="zero-padded number width (default: 3)")
    parser.add_argument("--start-index", type=int, default=1,
                        help="first numeric id (default: 1)")
    parser.add_argument("--base-port", type=int, default=18001,
                        help="first receiver port; each instance gets base+offset")
    parser.add_argument("--host", default="127.0.0.1",
                        help="receiver listen address (default: 127.0.0.1)")
    parser.add_argument("--state-prefix", default="rl_state_",
                        help="state file name prefix (default: rl_state_)")
    parser.add_argument("--state-dir", default=None,
                        help="directory for state/log files (default: <run-dir>/state; "
                             "pass the game's persistentDataPath for the legacy layout)")
    parser.add_argument("--save-dir", default=None,
                        help="directory holding the game's user*.dat saves, used only to "
                             "pick a slot (default: the game's persistentDataPath)")
    parser.add_argument("--save-slot", type=int, default=None,
                        help="save slot to load from the title screen (0..4; default: the "
                             "newest user*.dat)")
    parser.add_argument("--no-auto-load", action="store_true",
                        help="do not ask the receiver to load a save automatically")
    parser.add_argument("--no-clear-on-fight-end", action="store_true",
                        help="do not clear the state file at the next fight after "
                             "boss_defeated/player_dead")
    parser.add_argument("--state-file-max-mb", type=float, default=64.0,
                        help="clear whenever the state file reaches this size "
                             "(0 disables; default: 64)")
    parser.add_argument("--run-dir", default="runs/live",
                        help="where per-instance configs and the registry are written")
    parser.add_argument("--game-exe", default=None,
                        help="Hollow Knight executable; required unless --no-launch")
    parser.add_argument("--boss", default=None,
                        help="generate a training config from configs/bosses/NAME")
    parser.add_argument("--template", default=None,
                        help="generate a training config from this YAML instead of --boss")
    parser.add_argument("--eval-instances", type=int, default=None,
                        help="make N instances evaluation instances, preferring the rendered "
                             "window; they run the deterministic policy, never enter the "
                             "rollout, and training never resets them (default: 1 when "
                             "--instances >= 2, so the window is the eval instance; else 0). "
                             "A rendered eval instance is continuous: it fights on, resetting "
                             "when a fight ends, instead of pausing between eval passes.")
    parser.add_argument("--no-launch", action="store_true",
                        help="write and validate configs, but do not start the game")
    parser.add_argument("--skip-port-check", action="store_true",
                        help="do not probe whether the ports can be bound")
    parser.add_argument("--no-junction", action="store_true",
                        help="launch every process from the same exe path; Unity rejects "
                             "the second one, so this is for a single instance only")
    parser.add_argument("--wait", action="store_true",
                        help="wait for every launched process to exit")
    parser.add_argument("--render", choices=("first", "all", "none"), default="first",
                        help="which instances get a rendered window: first (default, "
                             "instance_001 only), all, or none.  Every other instance "
                             "runs with -batchmode -nographics and its own -logFile.")
    parser.add_argument("--no-emit-terrain", action="store_true",
                        help="tell the producer not to write the terrain array (smaller "
                             "state records; use when the model has no terrain encoder)")
    parser.add_argument("--time-scale", type=float, default=3.0,
                        help="Time.timeScale held by every headless instance (default: 3). "
                             "A rendered instance stays at 1 so its window is watchable. "
                             "The generated training config records the same factor as "
                             "episode.game_speed, so the policy keeps deciding the same "
                             "number of times per GAME second and only wall-clock "
                             "throughput changes.  1 disables the speed-up.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.boss and args.template:
        raise ConfigError("--boss and --template are mutually exclusive")
    eval_instances = (
        default_eval_instances(args.instances)
        if args.eval_instances is None
        else int(args.eval_instances)
    )

    plans = build_plans(
        count=args.instances,
        run_dir=args.run_dir,
        base_port=args.base_port,
        id_prefix=args.instance_prefix,
        id_width=args.instance_width,
        start_index=args.start_index,
        host=args.host,
        state_prefix=args.state_prefix,
        state_dir=args.state_dir,
        save_dir=args.save_dir,
        save_slot=args.save_slot,
        auto_load_save=not args.no_auto_load,
        clear_on_fight_end=not args.no_clear_on_fight_end,
        state_file_max_bytes=int(args.state_file_max_mb * 1024 * 1024),
        emit_terrain=not args.no_emit_terrain,
        render=args.render,
        time_scale=args.time_scale,
    )

    if not args.skip_port_check:
        problems = check_ports(plans)
        if problems:
            for problem in problems:
                print(f"error: {problem}", file=sys.stderr)
            return 2

    registry = write_plans(plans)
    print(f"per-instance mod configs -> {plans[0].config_path.parent}")
    for plan in plans:
        print(f"  {plan.instance_id:16s} state={plan.state_source_path}")
        print(f"  {'':16s} endpoint={plan.action_endpoint}  config={plan.config_path}")
        print(f"  {'':16s} auto_load_save={plan.auto_load_save}  save_slot={plan.save_slot}")
        print(f"  {'':16s} clear_on_fight_end={plan.clear_state_on_fight_end}"
              f"  state_file_max_bytes={plan.state_file_max_bytes}")
        mode = "window" if plan.render else f"headless -> {plan.player_log_path}"
        print(f"  {'':16s} render={mode}  time_scale={plan.time_scale:g}")
    print(f"registry -> {registry}")

    if args.boss or args.template:
        document = _load_template(boss=args.boss, template=args.template)
        output = Path(args.run_dir) / "train.yaml"
        written = write_training_config(
            plans, document, output, eval_instances=eval_instances)
        roles = assign_instance_roles(plans, eval_instances)
        print("instance roles   -> " + ", ".join(
            f"{instance_id}={role}" for instance_id, role in roles.items()))
        print(f"training config -> {written}")

    if args.no_launch:
        print("not launching (--no-launch)")
        return 0
    if not args.game_exe:
        print("error: --game-exe is required to launch (or pass --no-launch)",
              file=sys.stderr)
        return 2

    pids = launch(plans, args.game_exe, run_dir=args.run_dir,
                  use_junctions=not args.no_junction, wait=args.wait)
    _write_registry(plans, pids=pids)
    print(f"launched {len(pids)} process(es).")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
