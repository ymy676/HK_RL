#!/usr/bin/env python
"""List the Godhome boss scenes the receiver has catalogued.

An arena's scene name is a Unity **scene asset**, not code, so there is nowhere in either
this project or the game's managed assemblies to simply read it off.  The receiver
therefore writes the statues it can see into ``hk_rl_statues.json`` beside its DLL -- which
it can do for free, because starting a fight has already put the knight in ``GG_Workshop``
with the statues loaded -- and this script prints that file.  Choosing a
``reset.boss_scene`` then becomes a lookup rather than a guess.

You must have run at least one reset (or ``python -m hk_rl_env.cli reset``) with the game in
the Hall of Gods for the file to exist.

Usage::

    python scripts/list_bosses.py
    python scripts/list_bosses.py --plugin-dir ".../Managed/Mods/HKRLReceiver"
    python scripts/list_bosses.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

#: Last-resort default for this machine.  ``HKRL_PLUGIN_DIR`` (or ``HK_GAME_DIR``) overrides
#: it, so a normal install does not depend on this literal.
DEFAULT_PLUGIN_DIR = (
    r"E:\Games\Hollow Knight V 1.5.78.11833\hollow_knight\Hollow Knight"
    r"\Hollow Knight_Data\Managed\Mods\HKRLReceiver"
)

CATALOG_NAME = "hk_rl_statues.json"
CATALOG_PREFIX = "hk_rl_statues_"


def default_plugin_dir() -> str:
    override = os.environ.get("HKRL_PLUGIN_DIR")
    if override:
        return override
    game = os.environ.get("HK_GAME_DIR")
    if game:
        return str(Path(game) / "Hollow Knight_Data" / "Managed" / "Mods" / "HKRLReceiver")
    return DEFAULT_PLUGIN_DIR


def load_catalog(
    plugin_dir: Path,
    *,
    catalog_name: str | None = None,
    instance_id: str | None = None,
) -> dict[str, Any]:
    """Read one catalogue.

    A single-instance install writes ``hk_rl_statues.json``.  A per-instance install writes
    ``hk_rl_statues_<instance_id>.json``; when no instance is named and several exist, this
    refuses rather than picking one at random.
    """
    if catalog_name and instance_id:
        raise ValueError("--catalog and --instance-id are mutually exclusive")

    if instance_id:
        path = plugin_dir / (CATALOG_PREFIX + instance_id + ".json")
    elif catalog_name:
        path = plugin_dir / catalog_name
    else:
        path = plugin_dir / CATALOG_NAME
        if not path.exists():
            per_instance = sorted(plugin_dir.glob(CATALOG_PREFIX + "*.json"))
            if len(per_instance) == 1:
                path = per_instance[0]
            elif len(per_instance) > 1:
                names = ", ".join(p.name for p in per_instance)
                raise FileNotFoundError(
                    f"several per-instance catalogues in {plugin_dir} ({names}); pass "
                    f"--instance-id <id> (or --catalog <file>)"
                )

    if not path.exists():
        raise FileNotFoundError(
            f"no statue catalogue at {path}.  The receiver writes it the first time it is "
            f"asked to start a fight; run `python -m hk_rl_env.cli reset --config "
            f"configs/live_example.yaml --scene <scene>` with the game in the Hall of Gods."
        )
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("bosses"), list):
        raise ValueError(f"{path} is not a statue catalogue (expected a 'bosses' list)")
    return data


def report(catalog: dict[str, Any]) -> None:
    bosses = catalog["bosses"]
    print(f"statue catalogue written {catalog.get('written_at', '?')} "
          f"(room: {catalog.get('scene', '?')})")
    print()
    if not bosses:
        print("no bosses listed.")
        return
    # An embedded newline in a scene name would silently break the table; there is no
    # reason for one, so refuse rather than print something misleading.
    width = max(len(str(entry.get("scene") or "?")) for entry in bosses)
    for entry in sorted(bosses, key=lambda e: (str(e.get("scene")), str(e.get("version")))):
        scene = str(entry.get("scene") or "?")
        tiers = entry.get("tiers") or []
        flags = []
        if entry.get("version") == "dream":
            flags.append("dream")
        if entry.get("always_unlocked"):
            flags.append("always-unlocked")
        elif not entry.get("unlocked"):
            flags.append("LOCKED")
        suffix = f"  [{', '.join(flags)}]" if flags else ""
        print(f"  {scene:<{width}}  tiers={tiers}  statue={entry.get('statue')}{suffix}")
    print()
    print("Use a scene name as reset.boss_scene (or --scene) and the tier index as reset.level.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plugin-dir", default=default_plugin_dir(),
                        help="the receiver's install folder (default: %(default)s)")
    parser.add_argument("--instance-id", default=None,
                        help="read hk_rl_statues_<ID>.json (a per-instance install)")
    parser.add_argument("--catalog", default=None,
                        help="read this catalogue file name under --plugin-dir")
    parser.add_argument("--json", action="store_true", help="print the raw catalogue")
    args = parser.parse_args(argv)

    try:
        catalog = load_catalog(
            Path(args.plugin_dir),
            catalog_name=args.catalog,
            instance_id=args.instance_id,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    if args.json:
        print(json.dumps(catalog, indent=2))
    else:
        report(catalog)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
