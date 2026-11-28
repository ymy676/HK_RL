"""Command-line entry points.

None of these launches or attaches to Hollow Knight.  ``live`` only builds the environment,
so it reports a precise error when the receiver or the state file is missing rather than
appearing to work.  ``reset`` sends one fight-restart command to an already running receiver.

Usage::

    python -m hk_rl_env.cli run-mock --config configs/mock_single.yaml --steps 10
    python -m hk_rl_env.cli replay   --config <replay.yaml> --steps 20
    python -m hk_rl_env.cli describe-observation
    python -m hk_rl_env.cli describe-actions
    python -m hk_rl_env.cli describe-reward --config configs/reward.yaml
    python -m hk_rl_env.cli rollout  --config configs/mock_single.yaml --steps 20
    python -m hk_rl_env.cli live     --config configs/live_example.yaml
    python -m hk_rl_env.cli reset    --config configs/live_example.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .action.spec import ACTION_BUTTONS, ACTION_DIM, DEFAULT_BUTTON_BINDINGS, NOOP_BUTTON
from .action.transports import TransportError
from .config import (
    EnvConfig,
    Mode,
    RewardConfig,
    load_boss_instances,
    load_instances,
    load_reward_config,
)
from .envs.hk_env import HollowKnightEnv, LiveIntegrationUnavailable, build_action_client, build_state_source
from .instances import MultiInstanceManager, build_env
from .observation.spec import make_spec
from .rl.replay import ReplayBuffer
from .rl.sampler import collect_transitions

__all__ = ["main", "build_parser"]


def _build_env(config: EnvConfig) -> HollowKnightEnv:
    return HollowKnightEnv(config, state_source=build_state_source(config),
                           action_client=build_action_client(config))


def cmd_run_mock(args: argparse.Namespace) -> int:
    instance_config = load_instances(args.config)
    for config in instance_config.instances:
        if config.mode is not Mode.MOCK:
            print(f"error: instance {config.instance_id!r} is mode {config.mode.value!r}, "
                  f"not mock", file=sys.stderr)
            return 2
    manager = MultiInstanceManager(instance_config)
    try:
        manager.build()
        snapshots = manager.run_concurrently(steps_per_worker=args.steps, timeout=60.0)
        print(json.dumps({k: v.as_dict() for k, v in snapshots.items()}, indent=2, default=str))
    finally:
        manager.close()
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    instance_config = load_instances(args.config)
    exit_code = 0
    for config in instance_config.instances:
        if config.mode is not Mode.REPLAY:
            print(f"error: instance {config.instance_id!r} is mode {config.mode.value!r}, "
                  f"not replay", file=sys.stderr)
            return 2
        env = _build_env(config)
        try:
            observation, info = env.reset()
            print(f"[{config.instance_id}] reset: frame={info['frame_id']} "
                  f"usable={info['state']['usable']}")
            total = 0.0
            for step in range(args.steps):
                # Replay ignores the action; a deterministic one-button round-robin keeps
                # the run reproducible.
                action = [1 if index == step % ACTION_DIM else 0 for index in range(ACTION_DIM)]
                observation, reward, terminated, truncated, info = env.step(action)
                total += reward
                if terminated or truncated:
                    print(f"[{config.instance_id}] episode ended after {step + 1} steps: "
                          f"{info['episode']['reason']} (return={total:.4f})")
                    break
            else:
                print(f"[{config.instance_id}] ran {args.steps} steps, return={total:.4f}")
        finally:
            env.close()
    return exit_code


def cmd_describe_observation(args: argparse.Namespace) -> int:
    spec = make_spec()
    space = spec.observation_space()
    print(f"observation dims: player={spec.player_dim} boss={spec.boss_dim} "
          f"threat={spec.threat_dim} terrain={spec.terrain_dim}")
    for key, sub in space.spaces.items():
        print(f"  {key:16s} shape={tuple(sub.shape)} dtype={sub.dtype}")
    if args.full:
        print()
        for row in spec.describe():
            print(f"  {row['array']}.{row['segment']}[{row['start']}:{row['start'] + row['size']}] "
                  f"[{row['low']}, {row['high']}]")
            print(f"      {row['doc']}")
    return 0


def cmd_describe_actions(args: argparse.Namespace) -> int:
    print(f"action space: MultiBinary({ACTION_DIM}) -- one binary slot per button, plus "
          f"the noop mask, in bit order")
    for index, token in enumerate(ACTION_BUTTONS):
        if token == NOOP_BUTTON:
            print(f"  bit {index}  {token:8s} mask: holds nothing, whatever else is set")
            continue
        binding = DEFAULT_BUTTON_BINDINGS.get(token)
        shown = binding if binding else "(unbound)"
        print(f"  bit {index}  {token:8s} input={shown}")
    print()
    print("A command sets the held button state: a 1 means hold that button, a 0 means "
          "release it, and the state persists until a later command changes it.  Unbound "
          "tokens pass through as-is; ActionConfig.button_bindings overrides per instance.")
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    """Build the live environment, reporting precisely when it cannot be built."""
    instance_config = load_instances(args.config)
    config = instance_config.instances[0]
    try:
        _build_env(config)
    except LiveIntegrationUnavailable as exc:
        print(f"live mode unavailable: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001 - report, do not traceback
        print(f"live mode unavailable ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 3
    print(f"live environment constructed for {config.instance_id!r} "
          f"(state: {config.state_source_path}, actions: {config.action_endpoint}).  "
          f"Send a command through the action endpoint to exercise the receiver.")
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    """Send one fight-restart command to the receiver and report its phases.

    This is the manual reset path: it uses the plain
    action client, prints the ack chain as it arrives, and exits non-zero if the fight did
    not go live.  It sends input to a running game -- that is the whole point -- so it is
    not part of the offline suite.
    """
    instance_config = load_boss_instances(args.boss) if args.boss else load_instances(args.config)
    config = instance_config.instances[0]

    scene = args.scene or config.reset.boss_scene
    if not scene:
        print("error: no arena given; pass --scene or set reset.boss_scene in the config "
              "(scripts/list_bosses.py prints the valid scene names)", file=sys.stderr)
        return 2
    level = args.level if args.level is not None else config.reset.level
    timeout_ms = args.timeout_ms if args.timeout_ms is not None else config.reset.receiver_timeout_ms

    try:
        client = build_action_client(config)
    except (LiveIntegrationUnavailable, TransportError) as exc:
        print(f"cannot reach the receiver at {config.action_endpoint}: {exc}", file=sys.stderr)
        print("  - is Hollow Knight running with the HKRLReceiver plugin installed?", file=sys.stderr)
        print("  - does HKRLReceiver.json's host/port match the config's action_endpoint?",
              file=sys.stderr)
        return 3

    try:
        handle = client.send_reset(scene, level=level, timeout_ms=timeout_ms)
        print(f"reset {handle.request_id}: scene={scene!r} level={level} "
              f"receiver budget={timeout_ms}ms")
        ok, reason = client.wait_for_reset(handle.request_id, timeout=args.timeout)
        for ack in handle.acks:
            print(f"  {ack.status.value:<9s} {ack.detail}")
        print()
        print(f"{'fight live' if ok else 'FAILED'}: {reason}")
        return 0 if ok else 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    finally:
        client.close()


def cmd_describe_reward(args: argparse.Namespace) -> int:
    """Print the reward manager's weights (from a file, or the defaults)."""
    config = load_reward_config(args.config) if args.config else RewardConfig()
    print(f"reward weights ({'from ' + args.config if args.config else 'defaults'}):")
    for field_name in _reward_weight_fields():
        value = getattr(config, field_name)
        print(f"  {field_name:28s} {value}")
    terms = (
        "damage_dealt", "damage_taken", "boss_defeat", "distance_shaping",
        "distance_band", "whiffed_attack", "whiffed_spell", "step_penalty",
        "noop_reward", "state_timeout_penalty", "action_failure_penalty", "action_penalty",
    )
    print()
    print("weighted reward terms (each reported raw and weighted in info['reward']):")
    for term in terms:
        print(f"  {term}")
    return 0


def _reward_weight_fields() -> list[str]:
    from dataclasses import fields

    return [f.name for f in fields(RewardConfig)]


def cmd_rollout(args: argparse.Namespace) -> int:
    """Offline demo: collect mock rollouts into a replay buffer and draw a sample."""
    instance_config = load_instances(args.config)
    envs = [build_env(c) for c in instance_config.instances]
    buffer = ReplayBuffer(args.buffer_size, seed=args.seed)
    try:
        stats = collect_transitions(envs, buffer, steps=args.steps, seed=args.seed)
        print(json.dumps({k: v.as_dict() for k, v in stats.items()}, indent=2, default=str))
        print()
        print("replay buffer: " + json.dumps(buffer.summary(), default=str))
        size = min(args.batch_size, len(buffer))
        if size:
            batch = buffer.sample(size)
            print(f"sampled batch: size={len(batch)} "
                  f"obs['player']={batch.obs['player'].shape} "
                  f"mean_reward={float(batch.reward.mean()):.4f}")
    finally:
        for env in envs:
            env.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hk_rl_env", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    mock = sub.add_parser("run-mock", help="run the configured mock instances")
    mock.add_argument("--config", required=True)
    mock.add_argument("--steps", type=int, default=10)
    mock.set_defaults(func=cmd_run_mock)

    replay = sub.add_parser("replay", help="replay a recorded/synthetic JSONL file")
    replay.add_argument("--config", required=True)
    replay.add_argument("--steps", type=int, default=20)
    replay.set_defaults(func=cmd_replay)

    describe_obs = sub.add_parser("describe-observation", help="print the observation contract")
    describe_obs.add_argument("--full", action="store_true", help="include per-feature docs")
    describe_obs.set_defaults(func=cmd_describe_observation)

    describe_act = sub.add_parser("describe-actions", help="print the action table")
    describe_act.set_defaults(func=cmd_describe_actions)

    describe_reward = sub.add_parser("describe-reward", help="print the reward weights")
    describe_reward.add_argument("--config", default=None,
                                 help="reward YAML file (default: built-in defaults)")
    describe_reward.set_defaults(func=cmd_describe_reward)

    rollout = sub.add_parser("rollout", help="collect mock rollouts into a replay buffer")
    rollout.add_argument("--config", required=True)
    rollout.add_argument("--steps", type=int, default=20, help="steps per environment")
    rollout.add_argument("--buffer-size", type=int, default=1000)
    rollout.add_argument("--batch-size", type=int, default=8)
    rollout.add_argument("--seed", type=int, default=0)
    rollout.set_defaults(func=cmd_rollout)

    live = sub.add_parser("live", help="build the live environment (needs a receiver)")
    live.add_argument("--config", required=True)
    live.set_defaults(func=cmd_live)

    reset = sub.add_parser(
        "reset", help="send one fight-restart to the receiver (drives the real game)")
    reset_source = reset.add_mutually_exclusive_group(required=True)
    reset_source.add_argument("--config", default=None)
    reset_source.add_argument("--boss", default=None, metavar="NAME",
                              help="load configs/bosses/NAME/ (its reset.boss_scene is used)")
    reset.add_argument("--scene", default=None,
                       help="arena scene name (default: reset.boss_scene from the config)")
    reset.add_argument("--level", type=int, default=None,
                       help="Hall of Gods attunement tier 0/1/2 (default: reset.level)")
    reset.add_argument("--timeout-ms", type=int, default=None,
                       help="the receiver's budget (default: reset.receiver_timeout_ms)")
    reset.add_argument("--timeout", type=float, default=60.0,
                       help="how long to wait for the fight to go live (default: %(default)s)")
    reset.set_defaults(func=cmd_reset)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
