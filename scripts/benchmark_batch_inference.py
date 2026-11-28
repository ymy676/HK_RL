#!/usr/bin/env python
"""Benchmark batch-1 vs batched policy inference, without a game.

Compares, for the model built from a training configuration (optionally with a checkpoint):

* seven sequential ``policy.act`` calls;
* seven concurrent ``policy.act`` calls on seven threads (the old collection shape);
* one ``policy.act_batch`` of 1/2/4/7 rows.

It reports per-call / per-batch latency and aggregate decisions/s.  Use the CUDA numbers to
choose ``sampling.inference_gather_ms``; the CPU numbers are the fallback.  Nothing here launches
Hollow Knight or writes a rollout.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Sequence

from live_common import ROOT, fail, require_torch

from hk_rl_env.config import EnvConfig, Mode
from hk_rl_env.envs.hk_env import HollowKnightEnv
from model import HollowKnightActorCritic, ModelCheckpointError, load_model_checkpoint
from training.checkpoint import TrainingCheckpointError, load_training_checkpoint
from training.config import load_training_config
from training.policy import BernoulliPolicy
from training.trainer import configure_torch_threads, resolve_device


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="benchmark_batch_inference.py", description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "train_mock.yaml"),
        help="training YAML whose model/observation contract is benchmarked",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="optional training/model checkpoint; its architecture and weights win",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="device to benchmark (default: CUDA when available)",
    )
    parser.add_argument(
        "--batch-sizes",
        default="1,2,4,7",
        help="comma-separated act_batch sizes (default: %(default)s)",
    )
    parser.add_argument("--repeats", type=int, default=20,
                        help="timed repetitions per measurement (default: %(default)s)")
    parser.add_argument("--torch-threads", type=int, default=None,
                        help="torch.set_num_threads value for a CPU run")
    return parser


def _load_model(config_path: Path, checkpoint: Path | None, device):
    if checkpoint is not None:
        try:
            loaded = load_training_checkpoint(checkpoint, device=device, restore_torch_rng=False)
            return loaded.model
        except TrainingCheckpointError:
            try:
                return load_model_checkpoint(checkpoint, device=device).model
            except ModelCheckpointError as exc:
                raise RuntimeError(f"cannot load {checkpoint}: {exc}") from exc
    _instances, config = load_training_config(config_path)
    if config.model is None:
        raise RuntimeError(f"{config_path} names no model architecture")
    return HollowKnightActorCritic(config.model)


def _observation(model) -> dict:
    config = model.config.observation
    first_fsm = config.boss_fsm_vocab[0]
    env = HollowKnightEnv(
        EnvConfig(
            instance_id="bench-batch",
            mode=Mode.MOCK,
            observation=config,
            options={"mock": {"fsm_cycle": [first_fsm], "boss_defeat_step": None}},
        )
    )
    try:
        observation, _info = env.reset()
        return observation
    finally:
        env.close()


def _sync(device) -> None:
    if device.type == "cuda":
        import torch

        torch.cuda.synchronize(device)


def _timed(fn, *, repeats: int, device) -> float:
    _sync(device)
    started = time.perf_counter()
    for _ in range(repeats):
        fn()
    _sync(device)
    return (time.perf_counter() - started) / repeats


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    bad = require_torch()
    if bad is not None:
        return bad
    configure_torch_threads(args.torch_threads)
    try:
        device = resolve_device(args.device)
    except Exception as exc:  # noqa: BLE001 - an explicit unavailable device is a startup error
        return fail(str(exc))
    config_path = Path(args.config)
    if not config_path.is_file():
        return fail(f"--config does not exist: {config_path}")
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else None
    if checkpoint is not None and not checkpoint.is_file():
        return fail(f"--checkpoint does not exist: {checkpoint}")

    try:
        model = _load_model(config_path, checkpoint, device)
        observation = _observation(model)
    except Exception as exc:  # noqa: BLE001 - startup errors are the caller's
        return fail(f"{type(exc).__name__}: {exc}")

    policy = BernoulliPolicy(model, device=device, logit_clamp=20.0)
    sizes = [int(part) for part in args.batch_sizes.split(",") if part.strip()]
    if not sizes or any(size < 1 for size in sizes):
        return fail("--batch-sizes must be positive comma-separated integers")
    repeats = max(1, int(args.repeats))

    # Warm up lazily-compiled kernels and the real observation/batch conversion path.
    policy.act(observation)
    policy.act_batch([observation] * max(sizes))

    print(
        f"device={device} use_gru={model.config.use_gru} "
        f"fusion_out={model.config.fusion_output_dim} "
        f"gru_hidden={model.config.gru_hidden_dim} torch_threads="
        f"{args.torch_threads or 'default'}"
    )

    sequential = _timed(
        lambda: [policy.act(observation) for _ in range(7)], repeats=repeats, device=device
    )
    print(
        f"7 sequential act:  {sequential*1000:8.2f} ms/7-call  "
        f"{sequential/7*1000:8.2f} ms/call  {7/sequential:8.1f} decisions/s"
    )

    barrier = threading.Barrier(7)

    def concurrent_call() -> None:
        barrier.wait()
        policy.act(observation)

    def concurrent_round() -> None:
        threads = [threading.Thread(target=concurrent_call) for _ in range(7)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    concurrent = _timed(concurrent_round, repeats=repeats, device=device)
    print(
        f"7 concurrent act:  {concurrent*1000:8.2f} ms/wall  "
        f"{concurrent/7*1000:8.2f} ms/call  {7/concurrent:8.1f} decisions/s"
    )

    for size in sizes:
        batch = _timed(
            lambda size=size: policy.act_batch([observation] * size),
            repeats=repeats,
            device=device,
        )
        print(
            f"act_batch({size:>2d}):     {batch*1000:8.2f} ms/batch  "
            f"{batch/size*1000:8.2f} ms/row   {size/batch:8.1f} decisions/s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
