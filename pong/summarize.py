"""Summarise Pong runs under a directory.

    python -m pong.summarize                 # runs/pong
    python -m pong.summarize runs/pong --markdown

Reads ``metrics.jsonl`` so it also works on a run that is still in progress.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def summarize_run(run_dir: Path) -> dict[str, Any] | None:
    metrics = _read_jsonl(run_dir / "metrics.jsonl")
    updates = [record for record in metrics if record.get("type") == "update"]
    evals = [record for record in metrics if record.get("type") == "eval"]
    if not updates and not evals:
        return None
    config: dict[str, Any] = {}
    config_path = run_dir / "config.json"
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            config = {}
    summary: dict[str, Any] = {}
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}

    step = max([int(record.get("step", 0)) for record in updates + evals] or [0])
    best = max(evals, key=lambda record: record.get("eval_mean_return", float("-inf")), default=None)
    final = evals[-1] if evals else None
    return {
        "run": run_dir.name,
        "mode": config.get("obs_mode", "?"),
        "gru": config.get("use_gru", "?"),
        "step": step,
        "updates": len(updates),
        "best_mean": None if best is None else best.get("eval_mean_return"),
        "best_max": None if best is None else best.get("eval_max_return"),
        "best_step": None if best is None else best.get("step"),
        "final_mean": None if final is None else final.get("eval_mean_return"),
        "final_max": None if final is None else final.get("eval_max_return"),
        "final_perfect": None if final is None else final.get("eval_perfect_games"),
        "train_perfect": summary.get("train_perfect_games"),
        "perfect": summary.get("reach_perfect"),
        "seconds": summary.get("wall_time_seconds"),
    }


def _plot_evals(root: Path, out_path: Path, *, include: str | None = None) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib is not available; skipping plot")
        return
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    plotted = 0
    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir() or (include and include not in run_dir.name):
            continue
        evals = [r for r in _read_jsonl(run_dir / "metrics.jsonl") if r.get("type") == "eval"]
        if not evals:
            continue
        steps = [e["step"] for e in evals]
        means = [e.get("eval_mean_return") for e in evals]
        ax.plot(steps, means, marker="o", markersize=3, linewidth=1.4, label=run_dir.name)
        plotted += 1
    if not plotted:
        print("no eval records to plot")
        plt.close(fig)
        return
    ax.axhline(21.0, color="#16a34a", linestyle="--", linewidth=1.0, label="21-0 perfect")
    ax.axhline(0.0, color="#6b7280", linestyle=":", linewidth=1.0)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("evaluation return (points scored - points allowed)")
    ax.set_title("Atari Pong: deterministic evaluation")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"wrote {out_path}")


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:+.{digits}f}"
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default="runs/pong")
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--plot", default=None, help="write a combined eval-curve plot here")
    parser.add_argument("--include", default=None, help="only plot runs whose name contains this")
    args = parser.parse_args(argv)

    root = Path(args.root)
    rows = [row for row in (summarize_run(path) for path in sorted(root.iterdir()) if path.is_dir()) if row]
    if not rows:
        print(f"no runs under {root}")
        return 1

    headers = [
        "run", "mode", "gru", "step", "best mean", "best max", "best step",
        "final mean", "final max", "perfect", "min",
    ]
    table = []
    for row in rows:
        table.append(
            [
                row["run"], row["mode"], str(row["gru"]), f"{row['step']:,}",
                _fmt(row["best_mean"]), _fmt(row["best_max"], 0),
                str(row["best_step"]), _fmt(row["final_mean"]), _fmt(row["final_max"], 0),
                str(row["final_perfect"]), _fmt(row["seconds"] and row["seconds"] / 60.0),
            ]
        )
    if args.plot:
        _plot_evals(root, Path(args.plot), include=args.include)
    if args.markdown:
        print("| " + " | ".join(headers) + " |")
        print("| " + " | ".join("---" for _ in headers) + " |")
        for line in table:
            print("| " + " | ".join(line) + " |")
    else:
        widths = [max(len(headers[i]), *(len(line[i]) for line in table)) for i in range(len(headers))]
        print("  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
        print("  ".join("-" * widths[i] for i in range(len(headers))))
        for line in table:
            print("  ".join(line[i].ljust(widths[i]) for i in range(len(headers))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
