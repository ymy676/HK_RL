"""Train the Pong actor-critic for a fixed environment-step budget.

    python -m pong.train --total-steps 400000

A *step* is one policy decision.  With the default 4-frame skip, 400,000 decisions is
1,600,000 Atari frames.  The default schedule collects 16 environments x 125 decisions =
2,000 steps per PPO update, so 400k steps is exactly 200 updates.

Artifacts land in ``runs/pong/<run-name>/``:

    config.json           the complete, frozen configuration
    metrics.jsonl        one JSON object per update and per evaluation
    eval_episodes.jsonl  per-game evaluation results
    events.out.tfevents* TensorBoard scalars
    latest.pt            most recent checkpoint
    best.pt              checkpoint with the best evaluation mean return
    step_XXXXX.pt        periodic checkpoints
    training_curve.png    training/evaluation curves
    summary.json         the final answer, including whether a perfect game occurred

The evaluation policy is deterministic (argmax) by default.  Pong ends when one side reaches
21 points, so an episode return of exactly +21 is a 21-0 perfect game.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import PongConfig
from .env import make_env, make_vec_env
from .evaluate import EpisodeResult, evaluate, save_gif
from .model import PongActorCritic
from .ppo import collect_rollout, compute_gae, ppo_update

__all__ = ["main", "build_config", "build_model", "run_evaluation"]

CHECKPOINT_FORMAT = "pong-ppo-v1"


# --------------------------------------------------------------------------- config/CLI
def build_config(args: argparse.Namespace) -> PongConfig:
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PongConfig(
        n_envs=args.n_envs,
        rollout_len=args.rollout_len,
        total_steps=args.total_steps,
        obs_mode=args.obs_mode,
        frame_skip=args.frame_skip,
        screen_size=args.screen_size,
        stack=1 if args.obs_mode == "ram" else args.stack,
        sticky_actions=args.sticky_actions,
        clip_reward=not args.no_clip_reward,
        use_gru=args.use_gru,
        dropout=args.dropout,
        feature_dim=args.feature_dim,
        actor_gain=args.actor_gain,
        obs_norm=args.obs_norm,
        epochs=args.epochs,
        minibatch_envs=min(args.minibatch_envs, args.n_envs),
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip_coef,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm,
        learning_rate=args.lr,
        anneal_lr=not args.no_anneal_lr,
        adam_eps=args.adam_eps,
        normalize_advantage=not args.no_advantage_norm,
        target_kl=args.target_kl,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        eval_max_steps=args.eval_max_steps,
        eval_deterministic=not args.stochastic_eval,
        seed=args.seed,
        device=device,
        run_dir=args.run_dir,
        run_name=args.run_name,
        save_interval=args.save_interval,
        log_every=args.log_every,
    )
    return cfg


def build_model(cfg: PongConfig, num_actions: int = 6) -> PongActorCritic:
    return PongActorCritic(
        num_actions=num_actions,
        in_channels=cfg.stack,
        screen_size=cfg.screen_size,
        use_gru=cfg.use_gru,
        dropout=cfg.dropout,
        feature_dim=cfg.feature_dim,
        actor_gain=cfg.actor_gain,
        obs_norm=cfg.obs_norm,
        obs_mode=cfg.obs_mode,
        ram_dim=128,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--total-steps", type=int, default=400_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--rollout-len", type=int, default=125)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0 or cpu")
    parser.add_argument("--run-dir", default="runs/pong")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--log-every", type=int, default=1)

    parser.add_argument("--obs-mode", choices=["pixels", "ram"], default="pixels")
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--screen-size", type=int, default=84)
    parser.add_argument("--stack", type=int, default=4)
    parser.add_argument("--sticky-actions", type=float, default=0.0)
    parser.add_argument("--no-clip-reward", action="store_true")

    parser.add_argument("--use-gru", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--feature-dim", type=int, default=512)
    parser.add_argument("--actor-gain", type=float, default=1.0)
    parser.add_argument("--obs-norm", choices=["none", "frame", "global"], default="frame")

    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-envs", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.1)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--adam-eps", type=float, default=1.0e-5)
    parser.add_argument("--no-anneal-lr", action="store_true")
    parser.add_argument("--no-advantage-norm", action="store_true")
    parser.add_argument("--target-kl", type=float, default=None)

    parser.add_argument("--eval-interval", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--eval-max-steps", type=int, default=20_000)
    parser.add_argument("--stochastic-eval", action="store_true")
    parser.add_argument("--save-interval", type=int, default=50_000)

    parser.add_argument("--resume", default=None, help="checkpoint to continue training from")
    parser.add_argument("--eval-only", default=None, help="checkpoint to evaluate and exit")
    parser.add_argument(
        "--record-perfect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="record a GIF of the first perfect evaluation game, if one occurs",
    )
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- logging
class RunLogger:
    """JSONL + TensorBoard + stdout, with one directory per run."""

    def __init__(self, run_dir: Path, cfg: PongConfig) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = run_dir / "metrics.jsonl"
        self.eval_episodes_path = run_dir / "eval_episodes.jsonl"
        self._metrics = self.metrics_path.open("a", encoding="utf-8")
        self._episodes = self.eval_episodes_path.open("a", encoding="utf-8")
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))
        except Exception:  # tensorboard is optional
            self.writer = None
        (run_dir / "config.json").write_text(
            json.dumps(cfg.to_dict(), indent=2), encoding="utf-8"
        )

    def log(self, record: dict[str, Any]) -> None:
        self._metrics.write(json.dumps(record) + "\n")
        self._metrics.flush()
        if self.writer is not None:
            step = int(record.get("step", 0))
            kind = record.get("type")
            for key, value in record.items():
                if key in {"type", "step"} or not isinstance(value, (int, float)):
                    continue
                if math.isfinite(float(value)):
                    self.writer.add_scalar(f"{kind}/{key}", float(value), step)

    def log_episode(self, record: dict[str, Any]) -> None:
        self._episodes.write(json.dumps(record) + "\n")
        self._episodes.flush()

    def close(self) -> None:
        self._metrics.close()
        self._episodes.close()
        if self.writer is not None:
            self.writer.close()


# --------------------------------------------------------------------------- evaluation
def run_evaluation(
    model: PongActorCritic,
    env: Any,
    cfg: PongConfig,
    device: torch.device,
    *,
    episodes: int | None = None,
    deterministic: bool | None = None,
) -> tuple[list[EpisodeResult], dict[str, float]]:
    results = evaluate(
        model,
        env,
        episodes=cfg.eval_episodes if episodes is None else int(episodes),
        device=device,
        deterministic=cfg.eval_deterministic if deterministic is None else bool(deterministic),
        max_steps=cfg.eval_max_steps,
    )
    returns = np.asarray([r.return_ for r in results], dtype=np.float64)
    summary = {
        "eval_mean_return": float(returns.mean()),
        "eval_min_return": float(returns.min()),
        "eval_max_return": float(returns.max()),
        "eval_games": int(len(results)),
        "eval_perfect_games": int(sum(1 for r in results if r.perfect)),
        "eval_wins": int(sum(1 for r in results if r.scored == 21)),
        "eval_best_scored": int(max(r.scored for r in results)),
        "eval_best_allowed": int(min(r.allowed for r in results)),
        "eval_mean_length": float(np.mean([r.length for r in results])),
        "eval_mean_scored": float(np.mean([r.scored for r in results])),
        "eval_mean_allowed": float(np.mean([r.allowed for r in results])),
    }
    return results, summary


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(
    path: Path,
    model: PongActorCritic,
    optimizer: torch.optim.Optimizer,
    cfg: PongConfig,
    step: int,
    *,
    best_eval: dict[str, float] | None,
    eval_history: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "step": int(step),
        "config": cfg.to_dict(),
        "architecture": model.architecture_summary(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_eval": best_eval,
        "eval_history": eval_history,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    return payload


def config_from_dict(values: dict[str, Any]) -> PongConfig:
    """Rebuild a config from a checkpoint, tolerating fields added since it was written."""
    known = {field.name for field in fields(PongConfig)}
    return PongConfig(**{key: value for key, value in values.items() if key in known})


# --------------------------------------------------------------------------- plotting
def plot_curves(metrics_path: Path, out_dir: Path) -> list[Path]:
    """Plot the training and evaluation curves; returns the written paths."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    updates: list[dict[str, Any]] = []
    evals: list[dict[str, Any]] = []
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("type") == "update":
                    updates.append(record)
                elif record.get("type") == "eval":
                    evals.append(record)
    if not updates and not evals:
        return []

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)

    ax = axes[0]
    if updates:
        steps = np.asarray([u["step"] for u in updates], dtype=np.float64)
        returns = np.asarray([u.get("train_return_mean", np.nan) for u in updates], dtype=np.float64)
        ax.plot(steps, returns, color="#3b82f6", linewidth=1.6, label="rollout episode return (mean)")
        ax.axhline(21.0, color="#16a34a", linestyle="--", linewidth=1.0, label="perfect (21)")
        ax.axhline(0.0, color="#9ca3af", linestyle=":", linewidth=0.8)
        ax.set_xlabel("environment steps")
        ax.set_ylabel("episode return")
        ax.set_title("Training episodes")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.25)

    ax = axes[1]
    if evals:
        steps = np.asarray([e["step"] for e in evals], dtype=np.float64)
        mean = np.asarray([e["eval_mean_return"] for e in evals], dtype=np.float64)
        low = np.asarray([e["eval_min_return"] for e in evals], dtype=np.float64)
        high = np.asarray([e["eval_max_return"] for e in evals], dtype=np.float64)
        ax.fill_between(steps, low, high, color="#f59e0b", alpha=0.18, label="min-max")
        ax.plot(steps, mean, color="#f59e0b", linewidth=1.8, marker="o", markersize=3, label="mean")
        ax.axhline(21.0, color="#16a34a", linestyle="--", linewidth=1.0, label="perfect (21)")
        ax.set_xlabel("environment steps")
        ax.set_ylabel("episode return")
        ax.set_title("Deterministic evaluation")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.25)

    png = out_dir / "training_curve.png"
    svg = out_dir / "training_curve.svg"
    fig.savefig(png, dpi=150)
    fig.savefig(svg)
    plt.close(fig)
    return [png, svg]


# --------------------------------------------------------------------------- training
def _rolling_mean(values: list[float], window: int = 20) -> float:
    if not values:
        return float("nan")
    chunk = values[-window:]
    return float(np.mean(chunk))


def _unique_run_dir(base: Path) -> Path:
    if not base.exists():
        return base
    for index in range(2, 1000):
        candidate = base.parent / f"{base.name}_{index}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"could not find a free run directory next to {base}")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = build_config(args)
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    _seed_everything(cfg.seed)
    torch.backends.cudnn.benchmark = True

    # ---- evaluation-only mode -------------------------------------------------
    if args.eval_only:
        payload = load_checkpoint(args.eval_only, device)
        saved_cfg = config_from_dict(payload["config"])
        saved_cfg = replace(
            saved_cfg,
            eval_episodes=cfg.eval_episodes,
            eval_max_steps=cfg.eval_max_steps,
            eval_deterministic=cfg.eval_deterministic,
            device=cfg.device,
        )
        model = build_model(saved_cfg).to(device)
        model.load_state_dict(payload["model"])
        env = make_env(
            seed=90_001,
            obs_mode=saved_cfg.obs_mode,
            frame_skip=saved_cfg.frame_skip,
            screen_size=saved_cfg.screen_size,
            stack=saved_cfg.stack,
            sticky_actions=saved_cfg.sticky_actions,
            clip_reward=saved_cfg.clip_reward,
        )()
        results, summary = run_evaluation(model, env, saved_cfg, device)
        env.close()
        print(json.dumps({"checkpoint": str(args.eval_only), "step": payload["step"], **summary}, indent=2))
        for index, result in enumerate(results):
            print(json.dumps({"episode": index, **result.as_dict()}))
        return 0

    # ---- run directory ---------------------------------------------------------
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    variant = "gru" if cfg.use_gru else "ff"
    name = args.run_name or f"pong_ppo_{variant}_seed{cfg.seed}_{stamp}"
    run_dir = _unique_run_dir(Path(cfg.run_dir) / name)
    logger = RunLogger(run_dir, cfg)

    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps)
    rng = np.random.default_rng(cfg.seed)

    start_step = 0
    best_eval: dict[str, float] | None = None
    eval_history: list[dict[str, Any]] = []
    if args.resume:
        payload = load_checkpoint(args.resume, device)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload["step"])
        best_eval = payload.get("best_eval")
        eval_history = list(payload.get("eval_history", []))
        print(f"[resume] loaded {args.resume} at step {start_step:,}; environment state is fresh")

    print("=" * 78)
    print("Pong PPO benchmark for the HK actor-critic core")
    print("=" * 78)
    print(f"run dir      : {run_dir}")
    print(f"device       : {device}")
    print(f"observation  : {cfg.obs_mode}")
    print(f"model        : {json.dumps(model.architecture_summary())}")
    print(f"steps/update : {cfg.batch_steps:,}  ({cfg.n_envs} envs x {cfg.rollout_len})")
    print(f"budget       : {cfg.total_steps:,} decisions = {cfg.total_frames:,} frames "
          f"({cfg.planned_updates} updates)")
    print(f"eval         : every {cfg.eval_interval:,} steps, {cfg.eval_episodes} games, "
          f"{'deterministic' if cfg.eval_deterministic else 'stochastic'}")
    print("=" * 78)

    vec_env = make_vec_env(
        cfg.n_envs,
        seed=cfg.seed,
        obs_mode=cfg.obs_mode,
        env_id=cfg.env_id,
        frame_skip=cfg.frame_skip,
        screen_size=cfg.screen_size,
        stack=cfg.stack,
        sticky_actions=cfg.sticky_actions,
        clip_reward=cfg.clip_reward,
    )
    eval_env = make_env(
        seed=90_000,
        obs_mode=cfg.obs_mode,
        frame_skip=cfg.frame_skip,
        screen_size=cfg.screen_size,
        stack=cfg.stack,
        sticky_actions=cfg.sticky_actions,
        clip_reward=cfg.clip_reward,
    )()

    obs, _info = vec_env.reset(seed=cfg.seed)
    hidden = model.initial_hidden(cfg.n_envs, device=device)

    train_returns: list[float] = []
    train_perfect = 0
    train_episodes = 0
    first_perfect_step: int | None = None
    perfect_gif_saved = False

    # Initial evaluation, so the curve starts from an honest random-policy point.
    if start_step == 0:
        eval_results, eval_summary = run_evaluation(model, eval_env, cfg, device)
        record = {"type": "eval", "step": 0, **eval_summary, "wall_time": 0.0}
        logger.log(record)
        for result in eval_results:
            logger.log_episode({"step": 0, **result.as_dict()})
        eval_history.append(record)
        best_eval = record
        save_checkpoint(
            run_dir / "best.pt", model, optimizer, cfg, 0,
            best_eval=best_eval, eval_history=eval_history,
        )
        print(
            f"[eval     0/{cfg.total_steps:,}] mean {eval_summary['eval_mean_return']:+.2f} "
            f"max {eval_summary['eval_max_return']:+.0f} "
            f"perfect {eval_summary['eval_perfect_games']}/{eval_summary['eval_games']}"
        )

    steps = start_step
    next_eval = (steps // cfg.eval_interval + 1) * cfg.eval_interval
    update_index = 0
    start_wall = time.time()

    try:
        while steps < cfg.total_steps:
            update_index += 1
            progress = min(1.0, steps / cfg.total_steps)
            lr = cfg.learning_rate * (1.0 - progress) if cfg.anneal_lr else cfg.learning_rate
            _set_lr(optimizer, lr)

            collect_start = time.time()
            rollout, obs, hidden = collect_rollout(model, vec_env, obs, hidden, cfg, device)
            collect_time = time.time() - collect_start

            advantages, returns = compute_gae(
                rollout,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
                normalize_advantages=cfg.normalize_advantage,
            )
            update_start = time.time()
            stats = ppo_update(
                model,
                optimizer,
                rollout,
                advantages,
                returns,
                cfg=cfg,
                device=device,
                rng=rng,
            )
            update_time = time.time() - update_start
            steps += cfg.batch_steps

            for episode in rollout.episodes:
                train_returns.append(float(episode["return"]))
                train_episodes += 1
                if episode["perfect"]:
                    train_perfect += 1
                    if first_perfect_step is None:
                        first_perfect_step = steps
            episode_returns = [float(e["return"]) for e in rollout.episodes]
            record = {
                "type": "update",
                "step": steps,
                "update": update_index,
                "lr": lr,
                "train_return_mean": _rolling_mean(train_returns, 20),
                "train_rollout_return_mean": (
                    float(np.mean(episode_returns)) if episode_returns else float("nan")
                ),
                "train_rollout_return_max": (
                    float(np.max(episode_returns)) if episode_returns else float("nan")
                ),
                "train_episodes": train_episodes,
                "train_perfect": train_perfect,
                "collect_seconds": collect_time,
                "update_seconds": update_time,
                "wall_time": time.time() - start_wall,
                **stats,
            }
            logger.log(record)

            if update_index % max(1, cfg.log_every) == 0:
                elapsed = time.time() - start_wall
                eta = elapsed / max(1, update_index) * (cfg.planned_updates - update_index)
                print(
                    f"[step {steps:>7,}/{cfg.total_steps:,}] upd {update_index:>3}/{cfg.planned_updates} "
                    f"| trainR {record['train_return_mean']:+.2f} "
                    f"| pi {stats['policy_loss']:+.4f} v {stats['value_loss']:.4f} "
                    f"ent {stats['entropy']:.3f} kl {stats['approx_kl']:.4f} "
                    f"| lr {lr:.2e} | {elapsed:6.1f}s eta {eta:6.1f}s"
                )

            if steps % cfg.save_interval < cfg.batch_steps:
                save_checkpoint(
                    run_dir / f"step_{steps:07d}.pt", model, optimizer, cfg, steps,
                    best_eval=best_eval, eval_history=eval_history,
                )

            if steps >= next_eval:
                next_eval += cfg.eval_interval
                eval_results, eval_summary = run_evaluation(model, eval_env, cfg, device)
                eval_record = {
                    "type": "eval",
                    "step": steps,
                    "wall_time": time.time() - start_wall,
                    **eval_summary,
                }
                logger.log(eval_record)
                for result in eval_results:
                    logger.log_episode({"step": steps, **result.as_dict()})
                eval_history.append(eval_record)
                print(
                    f"[eval {steps:>7,}/{cfg.total_steps:,}] "
                    f"mean {eval_summary['eval_mean_return']:+.2f} "
                    f"max {eval_summary['eval_max_return']:+.0f} "
                    f"min {eval_summary['eval_min_return']:+.0f} "
                    f"perfect {eval_summary['eval_perfect_games']}/{eval_summary['eval_games']}"
                )
                improved = best_eval is None or (
                    eval_summary["eval_mean_return"], eval_summary["eval_max_return"]
                ) > (
                    best_eval.get("eval_mean_return", -math.inf),
                    best_eval.get("eval_max_return", -math.inf),
                )
                if improved:
                    best_eval = eval_record
                    save_checkpoint(
                        run_dir / "best.pt", model, optimizer, cfg, steps,
                        best_eval=best_eval, eval_history=eval_history,
                    )
                    print(f"           new best mean {eval_summary['eval_mean_return']:+.2f} -> best.pt")

                if eval_summary["eval_perfect_games"] and first_perfect_step is None:
                    first_perfect_step = steps
                if (
                    args.record_perfect
                    and not perfect_gif_saved
                    and eval_summary["eval_perfect_games"] > 0
                ):
                    perfect_gif_saved = _record_perfect(
                        model, cfg, device, run_dir / "perfect_game.gif"
                    )

            save_checkpoint(
                run_dir / "latest.pt", model, optimizer, cfg, steps,
                best_eval=best_eval, eval_history=eval_history,
            )
    except KeyboardInterrupt:
        print("\n[interrupt] saving latest checkpoint and summary")
    finally:
        vec_env.close()
        eval_env.close()

    # ---- final artifacts -------------------------------------------------------
    elapsed = time.time() - start_wall
    final_eval: dict[str, Any] | None = None
    if steps > 0:
        env = make_env(
            seed=99_000,
            obs_mode=cfg.obs_mode,
            frame_skip=cfg.frame_skip,
            screen_size=cfg.screen_size,
            stack=cfg.stack,
            sticky_actions=cfg.sticky_actions,
            clip_reward=cfg.clip_reward,
        )()
        final_results, final_summary = run_evaluation(
            model, env, cfg, device, episodes=max(cfg.eval_episodes, 5)
        )
        env.close()
        final_eval = {"step": steps, **final_summary}
        for result in final_results:
            logger.log_episode({"step": steps, "final": True, **result.as_dict()})
        if final_summary["eval_perfect_games"] and first_perfect_step is None:
            first_perfect_step = steps
        if args.record_perfect and not perfect_gif_saved and final_summary["eval_perfect_games"]:
            perfect_gif_saved = _record_perfect(
                model, cfg, device, run_dir / "perfect_game.gif"
            )

    plots = plot_curves(logger.metrics_path, run_dir)
    summary = {
        "run_dir": str(run_dir),
        "variant": "gru" if cfg.use_gru else "feedforward",
        "environment": cfg.env_id,
        "total_env_steps": int(steps),
        "total_atari_frames": int(steps * cfg.frame_skip),
        "updates": int(update_index),
        "wall_time_seconds": float(elapsed),
        "train_episodes": int(train_episodes),
        "train_perfect_games": int(train_perfect),
        "first_perfect_step": first_perfect_step,
        "best_eval": best_eval,
        "best_eval_wins": None if best_eval is None else best_eval.get("eval_wins"),
        "best_eval_best_scored": None if best_eval is None else best_eval.get("eval_best_scored"),
        "best_eval_best_allowed": None if best_eval is None else best_eval.get("eval_best_allowed"),
        "final_eval": final_eval,
        "reach_perfect": bool(
            (best_eval or {}).get("eval_perfect_games", 0)
            or (final_eval or {}).get("eval_perfect_games", 0)
            or train_perfect
        ),
        "config": cfg.to_dict(),
        "architecture": model.architecture_summary(),
        "plots": [str(path) for path in plots],
        "perfect_gif": str(run_dir / "perfect_game.gif") if perfect_gif_saved else None,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_checkpoint(
        run_dir / "latest.pt", model, optimizer, cfg, steps,
        best_eval=best_eval, eval_history=eval_history,
    )
    logger.close()

    print("=" * 78)
    print("FINAL")
    print(f"  steps            : {steps:,} decisions / {steps * cfg.frame_skip:,} Atari frames")
    print(f"  wall time        : {elapsed / 60.0:.1f} min")
    print(f"  train episodes   : {train_episodes:,}  perfect games: {train_perfect}")
    if best_eval is not None:
        print(f"  best eval        : mean {best_eval.get('eval_mean_return', float('nan')):+.2f}, "
              f"max {best_eval.get('eval_max_return', float('nan')):+.0f}, "
              f"perfect {best_eval.get('eval_perfect_games', 0)}/{best_eval.get('eval_games', 0)}")
    if final_eval is not None:
        print(f"  final eval       : mean {final_eval['eval_mean_return']:+.2f}, "
              f"max {final_eval['eval_max_return']:+.0f}, "
              f"perfect {final_eval['eval_perfect_games']}/{final_eval['eval_games']}")
    print(f"  perfect achieved : {'YES' if summary['reach_perfect'] else 'NO'}")
    print(f"  summary          : {run_dir / 'summary.json'}")
    if plots:
        print(f"  curve            : {plots[0]}")
    if perfect_gif_saved:
        print(f"  perfect gif      : {run_dir / 'perfect_game.gif'}")
    print("=" * 78)
    return 0


def _record_perfect(
    model: PongActorCritic, cfg: PongConfig, device: torch.device, path: Path
) -> bool:
    """Try a few rendered deterministic games; save the first 21-0 as a GIF."""
    env = make_env(
        seed=123_456,
        obs_mode=cfg.obs_mode,
        frame_skip=cfg.frame_skip,
        screen_size=cfg.screen_size,
        stack=cfg.stack,
        sticky_actions=cfg.sticky_actions,
        clip_reward=cfg.clip_reward,
        render_mode="rgb_array",
    )()
    try:
        for _attempt in range(6):
            results = evaluate(
                model,
                env,
                episodes=1,
                device=device,
                deterministic=cfg.eval_deterministic,
                max_steps=cfg.eval_max_steps,
                record=True,
            )
            result = results[0]
            if result.perfect and result.frames:
                save_gif(result.frames, str(path))
                return True
    finally:
        env.close()
    return False


if __name__ == "__main__":
    raise SystemExit(main())
