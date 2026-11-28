"""Enumerate the closed vocabularies the model needs, from a real state capture.

The observation contract one-hots every categorical field against a *closed* vocabulary
(``boss_fsm_vocab``, ``threat_type_vocab``, ``terrain_type_vocab``), and there is no
"unknown" slot: a token outside the list lights nothing, and the model then refuses the
frame.  The lists therefore have to be enumerated before training.  This script does that
from a real ``rl_state.jsonl`` capture, scoped to **one boss**.

    python scripts/extract_vocabularies.py --boss hornet_boss_1
    python scripts/extract_vocabularies.py <path> --boss "Hollow Knight" --yaml
    python scripts/extract_vocabularies.py --json > vocab.json
    python scripts/extract_vocabularies.py --boss absolute_radiance --write

``--write`` is the one that closes the loop: it writes the vocabularies straight into that
boss's configuration folder, ``configs/bosses/<boss>/vocabulary.yaml``, which training then
picks up with ``python -m training.cli train --boss <boss>``.  See ``docs/boss_configs.md``.

What it reports
---------------
* **Boss FSM states** — the ``bosses[].fsm`` control states seen for the named boss.  The
  singular ``boss`` block (which carries no name) is counted separately: its ``fsm`` can be a
  threat *action label* (``Laser``) rather than a control state, and the model encodes the
  primary ``bosses[]`` entry, so a disagreement between the two is shown rather than hidden.
* **Threat types** (``state == "active"``), **telegraph types** (``state == "warning"``) and
  **types with an unrecognised phase** (which the builder keeps as threats with no phase slot
  lit) — reported separately, because the contract distinguishes them.
* **Terrain types** (``terrain[].type``).

and prints ready-to-paste ``boss_fsm_vocab`` / ``threat_type_vocab`` / ``terrain_type_vocab``
tuples (and a YAML block with ``--yaml``).

Scoping, stated honestly
------------------------
The producer schema carries **no entity id and no entity-to-boss link**, so a hazard cannot
be attributed to the boss that spawned it.  The scope is therefore the *frame*: hazards and
terrain are collected from frames in which the named boss is present, which in practice means
that boss's fight.  That is the strongest scoping the data supports, and it is printed as
such.  A capture only ever shows states that occurred, so treat the result as evidence of
what the boss can emit, not as proof that the list is complete.

The record pipeline is the environment's own (``parse_line`` -> ``validate_record``), so a
value this script counts is exactly a value the observation builder would encode; a value it
skips (wrong type, malformed entity) is one the builder would also drop.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
from dataclasses import dataclass, field
from typing import Any, Counter, Iterable, Iterator, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hk_rl_env.config import (  # noqa: E402
    BOSS_CONFIG_NAME,
    BOSS_CONFIG_ROOT,
    BOSS_VOCABULARY_NAME,
    DEFAULT_STATE_PATH,
    boss_directory,
)
from hk_rl_env.state.parser import parse_line  # noqa: E402
from hk_rl_env.state.schema import CanonicalState  # noqa: E402
from hk_rl_env.state.validate import DEFAULT_MAX_ENTITIES_PER_LIST, validate_record  # noqa: E402

#: Phase tokens the contract defines; anything else is an unrecognised phase.
ACTIVE_PHASE = "active"
WARNING_PHASE = "warning"

#: The generated region of a boss vocabulary file.  Everything outside these two lines is
#: preserved by ``--write``, so a judgement call recorded next to the generated lists (for
#: example whether a token from the unnamed primary boss block belongs to this boss) is not
#: lost the next time the extractor runs.
BEGIN_MARKER = "# --- generated: scripts/extract_vocabularies.py --write ---"
END_MARKER = "# --- end generated ---"

#: Exit codes.  2 is an unreadable input (as before); 3 is a refusal to write.
EXIT_BAD_INPUT = 2
EXIT_REFUSED = 3


@dataclass
class VocabularyScan:
    """Everything one pass over a capture found."""

    path: str = ""
    boss_filter: str | None = None
    #: Every producer name whose frames are in scope.  A multi-boss fight can name its
    #: entities differently (the Godhome Mantis Lords use ``mantis_lord`` and
    #: ``mantis_lord_s1/s2/s3``), and the model may encode any of them as the primary
    #: depending on the producer's ordering, so their FSM states must be unioned.
    boss_group: tuple[str, ...] = ()

    lines: int = 0
    parsed: int = 0
    malformed: int = 0
    usable: int = 0
    matched: int = 0

    #: boss name -> number of frames it appeared in
    boss_frames: Counter[str] = field(default_factory=collections.Counter)
    #: boss name -> Counter over that boss's ``fsm`` tokens
    fsm_by_boss: dict[str, Counter[str]] = field(default_factory=dict)
    #: tokens from the unnamed singular ``boss`` block (reported for diagnostics: the model
    #: encodes the primary ``bosses[]`` entry's control FSM, not this block's action label)
    primary_fsm: Counter[str] = field(default_factory=collections.Counter)
    primary_frames: int = 0
    #: matched frames in which a named boss reported no FSM at all (JSON null)
    missing_fsm_frames: int = 0

    active_types: Counter[str] = field(default_factory=collections.Counter)
    telegraph_types: Counter[str] = field(default_factory=collections.Counter)
    unknown_phase_types: Counter[str] = field(default_factory=collections.Counter)
    unknown_phase_frames: int = 0
    terrain_types: Counter[str] = field(default_factory=collections.Counter)

    # ------------------------------------------------------------------ derived
    @property
    def boss_names(self) -> list[str]:
        return sorted(self.boss_frames)

    def selected_boss(self) -> str | None:
        """The boss the FSM vocabulary should be taken from.

        The explicit filter when given, else the only boss seen.  With several bosses seen
        and no filter there is no single answer, and the caller is asked to choose.
        """
        if self.boss_filter is not None:
            return self.boss_filter
        names = self.boss_names
        return names[0] if len(names) == 1 else None

    def fsm_counter(self) -> Counter[str] | None:
        """FSM tokens for the selected boss (or boss group), or ``None`` when none selected.

        With ``boss_group`` set, the result is the union over every named member.  The
        model's boss row can be any of them (the producer orders same-fight entities by
        HP), and the closed-vocabulary contract has no unknown slot, so every state any
        member can report belongs in the one shared vocabulary.
        """
        if self.boss_group:
            merged: Counter[str] = collections.Counter()
            for name in self.boss_group:
                merged.update(self.fsm_by_boss.get(name, collections.Counter()))
            return merged
        boss = self.selected_boss()
        if boss is None:
            return None
        return self.fsm_by_boss.get(boss, collections.Counter())

    def threat_types(self) -> Counter[str]:
        """Every threat/telegraph type seen, whichever phase it was reported in."""
        merged: Counter[str] = collections.Counter()
        for counter in (self.active_types, self.telegraph_types, self.unknown_phase_types):
            merged.update(counter)
        return merged

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "boss_filter": self.boss_filter,
            "boss_group": list(self.boss_group),
            "lines": self.lines,
            "parsed": self.parsed,
            "malformed": self.malformed,
            "usable_frames": self.usable,
            "matched_frames": self.matched,
            "boss_frames": dict(self.boss_frames),
            "fsm_by_boss": {name: dict(c) for name, c in sorted(self.fsm_by_boss.items())},
            "primary_boss_block_fsm": dict(self.primary_fsm),
            "primary_boss_block_frames": self.primary_frames,
            "missing_fsm_frames": self.missing_fsm_frames,
            "threat_types_active": dict(self.active_types),
            "threat_types_warning": dict(self.telegraph_types),
            "threat_types_unknown_phase": dict(self.unknown_phase_types),
            "threat_types_all": dict(self.threat_types()),
            "unknown_phase_frames": self.unknown_phase_frames,
            "terrain_types": dict(self.terrain_types),
        }


# ----------------------------------------------------------------------------- scan


def iter_states(path: str | pathlib.Path) -> Iterator[tuple[CanonicalState | None, str]]:
    """Yield ``(state, status)`` for every line of a capture.

    ``status`` is ``"ok"`` (a validated frame, possibly unusable), ``"malformed"`` (not
    JSON, or not an object) or ``"blank"``.  A malformed line never aborts the scan; the
    trailing line of a file the game is still writing counts as malformed, which is noted
    in the output.
    """
    with open(path, "rb") as handle:
        for raw in handle:
            outcome = parse_line(raw)
            if outcome.status == "ok":
                result = validate_record(
                    outcome.obj, max_entities_per_list=max(DEFAULT_MAX_ENTITIES_PER_LIST, 65536)
                )
                yield result.state, "ok"
            elif outcome.status == "empty":
                yield None, "blank"
            else:
                yield None, "malformed"


def scan_capture(
    path: str | pathlib.Path,
    *,
    boss: str | None = None,
    also_bosses: Sequence[str] = (),
    folder: str | None = None,
    limit: int | None = None,
) -> VocabularyScan:
    """One pass over a capture, collecting the vocabularies (optionally for a boss group).

    ``boss`` and each of ``also_bosses`` are producer names whose frames are in scope.  A
    multi-boss fight may name its entities differently (the Godhome Mantis Lords use
    ``mantis_lord`` plus ``mantis_lord_s1/s2/s3``); any of them can become the model's
    primary boss, so their FSM states are unioned into one closed vocabulary.
    ``folder`` is the folder label for :func:`write_vocabulary`; it defaults to ``boss``.
    """
    group = tuple(dict.fromkeys(name for name in (boss, *also_bosses) if name))
    label = folder if folder is not None else boss
    scan = VocabularyScan(path=str(path), boss_filter=label, boss_group=group)
    for state, status in iter_states(path):
        scan.lines += 1
        if status == "malformed":
            scan.malformed += 1
            continue
        if status == "blank" or state is None:
            continue
        scan.parsed += 1
        if state.usable:
            scan.usable += 1

        names = {b.name for b in state.bosses if b.name}
        if group and not (names & set(group)):
            continue
        if limit is not None and scan.matched >= limit:
            break
        scan.matched += 1

        scan.boss_frames.update(names)
        for entry in state.bosses:
            if not entry.name:
                continue
            if entry.fsm is None:
                if not group or entry.name in group:
                    scan.missing_fsm_frames += 1
                continue
            scan.fsm_by_boss.setdefault(entry.name, collections.Counter())[entry.fsm] += 1

        # The singular ``boss`` block's own tokens, reported separately because its
        # ``fsm`` may be a threat action label rather than a control state.  The model
        # encodes ``primary_boss()`` -- the ``bosses[]`` entry when present, whose
        # control FSM is what ``boss_fsm_vocab`` is enumerated from.
        primary = state.boss
        if primary is not None:
            scan.primary_frames += 1
            if primary.fsm is not None:
                scan.primary_fsm[primary.fsm] += 1

        unknown_phase_here = False
        for threat in state.threats:
            if threat.type is None:
                continue
            if threat.state == ACTIVE_PHASE:
                scan.active_types[threat.type] += 1
            elif threat.state == WARNING_PHASE:
                scan.telegraph_types[threat.type] += 1
            else:
                scan.unknown_phase_types[threat.type] += 1
                unknown_phase_here = True
        if unknown_phase_here:
            scan.unknown_phase_frames += 1

        for rect in state.terrain:
            if rect.type:
                scan.terrain_types[rect.type] += 1
    return scan


# --------------------------------------------------------------------------- output


def _ordered(counter: Counter[str], sort: str) -> list[str]:
    if sort == "name":
        return sorted(counter)
    return sorted(counter, key=lambda token: (-counter[token], token))


def _format_tuple(name: str, tokens: Iterable[str]) -> str:
    values = list(tokens)
    if not values:
        return f"{name} = ()  # nothing observed"
    body = "\n".join(f"    {json.dumps(token)}," for token in values)
    return f"{name} = (\n{body}\n)"


def _format_yaml(names: dict[str, list[str]]) -> str:
    lines = ["shared:", "  observation:"]
    for key, tokens in names.items():
        rendered = ", ".join(json.dumps(token) for token in tokens)
        lines.append(f"    {key}: [{rendered}]")
    return "\n".join(lines)


def _counts_block(label: str, counter: Counter[str], sort: str, *, indent: str = "  ") -> str:
    """A label plus one aligned ``count  token`` line per distinct token."""
    tokens = _ordered(counter, sort)
    width = max((len(str(counter[token])) for token in tokens), default=1)
    lines = [f"{label} - {len(tokens)} distinct"]
    lines.extend(f"{indent}{counter[token]:>{width}}  {ascii(token)}" for token in tokens)
    return "\n".join(lines)


def render_text(scan: VocabularyScan, *, sort: str, yaml_block: bool) -> str:
    out: list[str] = []
    scope = (
        f"boss group {list(scan.boss_group)}"
        if len(scan.boss_group) > 1
        else (f"boss {scan.boss_filter!r}" if scan.boss_filter else "all bosses")
    )
    out.append(f"Scanned {scan.path}")
    out.append(
        f"  {scan.lines} lines | {scan.parsed} parsed | {scan.malformed} malformed "
        "(a trailing partial line counts here if the game is still writing)"
    )
    out.append(f"  {scan.usable} usable frames | {scan.matched} matched ({scope})")
    out.append("")
    out.append("Bosses seen (frames):")
    for name in scan.boss_names:
        out.append(f"  {scan.boss_frames[name]:>8}  {ascii(name)}")
    out.append(
        f"  primary `boss` block present in {scan.primary_frames} matched frames "
        "(unnamed; a compatibility view -- the model encodes bosses[].fsm)"
    )
    if scan.missing_fsm_frames:
        out.append(
            f"  WARNING: {scan.missing_fsm_frames} frames had a boss with no `fsm` (JSON "
            "null). Those frames light no FSM slot and the model will reject them."
        )
    out.append("")

    selected = scan.selected_boss()
    fsm = scan.fsm_counter()
    if fsm is not None and selected is not None:
        label = (
            f"FSM states for the group {list(scan.boss_group)}"
            if len(scan.boss_group) > 1
            else f"FSM states for {ascii(selected)}"
        )
        out.append(_counts_block(label, fsm, sort))
        if len(scan.boss_group) > 1:
            for name in scan.boss_group:
                out.append("")
                out.append(_counts_block(f"  {ascii(name)} fsm values",
                                         scan.fsm_by_boss.get(name, collections.Counter()),
                                         sort))
    else:
        out.append(
            "FSM states — several bosses seen; pass --boss to pick one. "
            f"Names: {scan.boss_names}"
        )
        for name in scan.boss_names:
            out.append("")
            out.append(_counts_block(f"  {ascii(name)} fsm values", scan.fsm_by_boss[name], sort))
    if scan.primary_fsm:
        out.append("")
        out.append(_counts_block("Primary `boss` block fsm values", scan.primary_fsm, sort))
        named = scan.fsm_counter() or collections.Counter()
        if selected is not None and set(scan.primary_fsm) - set(named):
            extra = sorted(set(scan.primary_fsm) - set(named))
            out.append(
                f"  NOTE: the unnamed primary block also reported {extra}, which "
                f"{ascii(selected)} never reported. These are threat action labels, not "
                "control states; the model encodes bosses[].fsm, so they do not belong in "
                "boss_fsm_vocab."
            )
    out.append("")

    out.append(_counts_block("Threat types (state == 'active')", scan.active_types, sort))
    out.append("")
    out.append(_counts_block("Telegraph types (state == 'warning')", scan.telegraph_types, sort))
    out.append("")
    if scan.unknown_phase_types:
        out.append(
            _counts_block(
                "Threat types with an unrecognised phase "
                f"({scan.unknown_phase_frames} frames; kept as threats, no phase slot lit)",
                scan.unknown_phase_types,
                sort,
            )
        )
    else:
        out.append("Threat types with an unrecognised phase - none")
    out.append("")
    out.append(_counts_block("Terrain types", scan.terrain_types, sort))
    out.append("")

    # ---- ready to paste -----------------------------------------------------
    out.append("=" * 78)
    out.append("Ready to paste (order defines the index; fix it once and keep it)")
    out.append("=" * 78)
    out.append("")
    if fsm is not None and selected is not None:
        out.append(f"# {ascii(selected)}")
        out.append(_format_tuple("boss_fsm_vocab", _ordered(fsm, sort)))
    else:
        out.append(
            "# boss_fsm_vocab: not printed — pass --boss <name> (FSM states are per boss)"
        )
    out.append("")
    out.append(_format_tuple("threat_type_vocab", _ordered(scan.threat_types(), sort)))
    out.append("")
    out.append(_format_tuple("terrain_type_vocab", _ordered(scan.terrain_types, sort)))
    out.append("")
    out.append("Then, in Python:")
    out.append("")
    out.append("    from hk_rl_env.config import ObservationConfig")
    out.append("    from model import ModelConfig, HollowKnightActorCritic")
    out.append("")
    out.append("    observation = ObservationConfig(boss_fsm_vocab=boss_fsm_vocab, ...)")
    out.append("    model = HollowKnightActorCritic(ModelConfig(observation=observation))")
    out.append("")
    out.append("and give the environment the same ObservationConfig.")
    if yaml_block:
        names: dict[str, list[str]] = {}
        if fsm is not None and selected is not None:
            names["boss_fsm_vocab"] = _ordered(fsm, sort)
        names["threat_type_vocab"] = _ordered(scan.threat_types(), sort)
        names["terrain_type_vocab"] = _ordered(scan.terrain_types, sort)
        out.append("")
        out.append("YAML:")
        out.append("")
        out.append(_format_yaml(names))
    return "\n".join(out)


class VocabularyWriteError(Exception):
    """Raised when the vocabularies cannot be written where ``--write`` was asked to put them."""


#: The header of a freshly created vocabulary file.  It says what generated the file, what
#: survives a re-run, and which of the two "boss names" this folder is named after -- that
#: last point because the producer's boss name and the game's scene name are different
#: namespaces and nothing maps one to the other automatically.
VOCABULARY_HEADER: tuple[str, ...] = (
    "# GENERATED FILE -- the region between the markers below is written by",
    "#   python scripts/extract_vocabularies.py <capture> --boss <boss> --write",
    "# Re-run it after any new capture; nothing here is hand-maintained.",
    "#",
    "# Everything OUTSIDE the markers is yours and survives a re-run, so record judgement",
    "# calls there.  The marked lists are the control states of this boss's `bosses[]`",
    "# entries; the singular `boss` block's `fsm` can instead be a threat action label",
    "# (`Laser`), which is not encoded by the model and does not belong in boss_fsm_vocab.",
    "#",
    "# This folder is named after the PRODUCER's boss name (`bosses[].name` in a capture,",
    "# e.g. absolute_radiance), or by an explicit --name for a fight whose entities the",
    "# producer names separately (the Godhome Mantis Lords).  The Unity scene name for",
    "# reset.boss_scene (e.g. GG_Radiance) is a different namespace and lives in",
    "# config.yaml; `python scripts/list_bosses.py` prints the valid scene names.",
    "",
    "observation:",
)


def _inline_list(tokens: Iterable[str]) -> str:
    """A flow-style YAML list, so one changed token changes exactly one line."""
    return ", ".join(json.dumps(token) for token in tokens)


#: A value line longer than this is written as a YAML block sequence instead of a flow list.
#: Real terrain vocabularies run to dozens of per-scene chunk names, and one 400-character
#: line is unreadable and undiffable.
MAX_INLINE_LINE = 100


def _vocabulary_value(
    key: str, counter: Counter[str], sort: str, indent: str
) -> list[str]:
    """``key: [...]`` on one line, or a ``key:`` header plus one ``- token`` per line."""
    tokens = _ordered(counter, sort)
    inline = f"{indent}{key}: [{_inline_list(tokens)}]"
    if tokens and len(inline) <= MAX_INLINE_LINE:
        return [inline]
    return [f"{indent}{key}:", *(f"{indent}  - {json.dumps(token)}" for token in tokens)]


def vocabulary_block(scan: VocabularyScan, *, sort: str, indent: str = "  ") -> list[str]:
    """The marked region: provenance comments plus the three vocabularies.

    ``scan.selected_boss()`` must not be ``None`` (the caller checks first); the FSM list is
    per boss and there is no meaningful default.
    """
    boss = scan.selected_boss()
    scope = (
        f"boss group {list(scan.boss_group)}"
        if len(scan.boss_group) > 1
        else (f"boss {boss!r}" if boss else "all bosses")
    )
    lines = [
        f"{indent}{BEGIN_MARKER}",
        f"{indent}# source: {scan.path}",
        f"{indent}# {scan.lines} lines, {scan.parsed} parsed, {scan.malformed} malformed; "
        f"{scan.matched} frames matched ({scope})",
    ]
    if len(scan.boss_group) > 1:
        lines.extend(
            [
                f"{indent}# FSM union over {list(scan.boss_group)}: the producer labels "
                "the entities of",
                f"{indent}# one fight separately and orders them by HP, so any of them can "
                "be the model's primary.",
            ]
        )
    lines.extend(
        [
            f"{indent}# hazards and terrain are scoped by frame -- the schema carries no",
            f"{indent}# entity-to-boss link, so nothing here is attributed to this boss.",
        ]
    )
    fsm = scan.fsm_counter()
    counters: tuple[tuple[str, Counter[str]], ...] = (
        ("boss_fsm_vocab", fsm if fsm is not None else collections.Counter()),
        ("threat_type_vocab", scan.threat_types()),
        ("terrain_type_vocab", scan.terrain_types),
    )
    for key, counter in counters:
        lines.extend(_vocabulary_value(key, counter, sort, indent))
    lines.append(f"{indent}{END_MARKER}")
    return lines


def _marker_index(lines: list[str], marker: str) -> int | None:
    for index, line in enumerate(lines):
        if line.strip() == marker:
            return index
    return None


def rewrite_vocabulary_text(existing: str, block: list[str]) -> str:
    """Replace the marked region in ``existing``, preserving every other byte.

    A file with only one of the two markers, or with no markers and no top-level
    ``observation:`` to anchor to, is refused rather than guessed at -- rewriting the wrong
    span would silently drop hand-written content.
    """
    lines = existing.splitlines()
    begin = _marker_index(lines, BEGIN_MARKER)
    end = _marker_index(lines, END_MARKER)
    if begin is not None and end is not None and end > begin:
        merged = [*lines[:begin], *block, *lines[end + 1 :]]
        return "\n".join(merged) + "\n"
    if begin is not None or end is not None:
        raise VocabularyWriteError(
            f"this file carries only one of the two markers ({BEGIN_MARKER!r} / "
            f"{END_MARKER!r}), so the generated region cannot be located.  Delete the stray "
            "marker, or delete the file and re-run to have it written from scratch."
        )
    anchor = _marker_index(lines, "observation:")
    if anchor is None:
        raise VocabularyWriteError(
            "this file has no generated markers and no top-level 'observation:' to insert "
            "them under, so rewriting it would risk dropping hand-written content.  Delete "
            "the file and re-run to have it written from scratch, or start it with "
            "'observation:'."
        )
    merged = [*lines[: anchor + 1], *block, *lines[anchor + 1 :]]
    return "\n".join(merged) + "\n"


def write_vocabulary(
    scan: VocabularyScan,
    *,
    sort: str,
    root: str | pathlib.Path = BOSS_CONFIG_ROOT,
) -> pathlib.Path:
    """Write ``root/<boss>/vocabulary.yaml``, creating the boss folder if it is missing."""
    boss = scan.selected_boss()
    if boss is None:
        raise VocabularyWriteError(
            f"several bosses were seen ({scan.boss_names}) and none was selected, so there is "
            "no single FSM vocabulary to write.  Pass --boss <name> (the producer's "
            "bosses[].name) or --name <folder> for a multi-boss group."
        )
    path = boss_directory(boss, root=root) / BOSS_VOCABULARY_NAME
    block = vocabulary_block(scan, sort=sort)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        text = rewrite_vocabulary_text(path.read_text(encoding="utf-8"), block)
    else:
        text = "\n".join([*VOCABULARY_HEADER, *block]) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract the closed categorical vocabularies for one boss from a "
                    "rl_state.jsonl capture.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "The schema carries no entity-to-boss link, so hazards and terrain are scoped "
            "by frame (frames in which the named boss is present), which in practice means "
            "that boss's fight.  With --write the vocabularies go straight into "
            "configs/bosses/<boss>/vocabulary.yaml, which training reads with "
            "`python -m training.cli train --boss <boss>` (see docs/boss_configs.md)."
        ),
    )
    parser.add_argument(
        "path", nargs="?", default=DEFAULT_STATE_PATH,
        help=f"the JSONL capture to scan (default: {DEFAULT_STATE_PATH})",
    )
    parser.add_argument(
        "--boss", default=None,
        help="restrict to frames where this boss name appears (and, with --write, the boss "
             "folder to write into unless --name is given)",
    )
    parser.add_argument(
        "--also-boss", action="append", default=[], metavar="NAME",
        help="another producer boss name in the same fight; may be repeated or "
             "comma-separated.  Its frames are in scope and its FSM states are unioned "
             "into boss_fsm_vocab, because the producer's HP ordering can make any of the "
             "fight's entities the model's primary boss.",
    )
    parser.add_argument(
        "--name", default=None,
        help="folder name for --write (and the label for a boss group); defaults to --boss",
    )
    parser.add_argument(
        "--sort", choices=("count", "name"), default="count",
        help="order for the printed and written vocabularies (default: count, most frequent "
             "first)",
    )
    parser.add_argument("--limit", type=int, default=None, help="stop after N matched frames")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--yaml", action="store_true", help="also print a YAML block")
    parser.add_argument(
        "--write", action="store_true",
        help="write the vocabularies into configs/bosses/<boss>/vocabulary.yaml (rewrites "
             "only the marked region, so notes outside it survive)",
    )
    parser.add_argument(
        "--bosses-root", type=pathlib.Path, default=BOSS_CONFIG_ROOT,
        help="root of the per-boss folders (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    path = pathlib.Path(args.path)
    if not path.exists():
        print(f"no such file: {path}", file=sys.stderr)
        return EXIT_BAD_INPUT

    also_bosses = tuple(
        name.strip()
        for chunk in args.also_boss
        for name in chunk.split(",")
        if name.strip()
    )
    scan = scan_capture(
        path, boss=args.boss, also_bosses=also_bosses, folder=args.name, limit=args.limit
    )

    # Refuse before printing a report nobody can act on: without a single selected boss there
    # is no FSM vocabulary, and an FSM vocabulary is the whole point of the write.
    if args.write and scan.selected_boss() is None:
        print(
            f"error: several bosses were seen ({scan.boss_names}) and none was selected, so "
            "there is no single FSM vocabulary to write.  Pass --boss <name> (the producer's "
            "bosses[].name) or --name <folder> for a multi-boss group.",
            file=sys.stderr,
        )
        return EXIT_REFUSED

    if args.json:
        print(json.dumps(scan.as_dict(), indent=2, sort_keys=True))
    else:
        print(render_text(scan, sort=args.sort, yaml_block=args.yaml))

    if args.write:
        try:
            written = write_vocabulary(scan, sort=args.sort, root=args.bosses_root)
        except VocabularyWriteError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        config_path = written.parent / BOSS_CONFIG_NAME
        print()
        print(f"wrote {written}")
        if config_path.is_file():
            print(f"  next: python -m training.cli describe-config --boss "
                  f"{scan.selected_boss()}")
        else:
            print(f"  next: write {config_path} by hand -- the tool does not invent a boss's "
                  "scene or its hyper-parameters.  It needs:")
            print("          reset.boss_scene    an arena SCENE name "
                  "(python scripts/list_bosses.py)")
            print("          mode / state_source_path / action_endpoint")
            print("          training.model and training.ppo/sampling")
            print("        then: python -m training.cli describe-config --boss "
                  f"{scan.selected_boss()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
