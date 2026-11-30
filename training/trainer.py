"""The training loop.

One rollout, one PPO update, one published policy version -- synchronised, never asynchronous:

    1. begin_rollout()      re-arm instances left mid-episode by the last sampling boundary
    2. collect()            every healthy training instance until the *global* target is met
    3. bootstrap values     V(next_obs) for genuinely truncated rows, using the stored
                            recurrent state that follows the row, and nothing else
    4. compute_gae()        advantages and returns, per environment, never across a boundary
    5. ppo.update()         n_epochs of minibatches over that rollout
    6. policy.publish()     the weights changed, so the policy version does
    7. metrics + eval + checkpoint
    8. rollout.clear()      and back to 1

Weights only ever move between rollouts, so every transition in a rollout was produced by
exactly the policy version that rollout records -- which
:class:`~training.collector.RolloutCollector` checks rather than assumes.  Collection is
synchronous by design; an asynchronous variant is out of scope for this first version.

Nothing here launches, attaches to or drives Hollow Knight.  In ``mock`` mode the whole loop
runs offline; in ``live`` mode it drives the same environment the rest of the project already
verified, over the same action channel.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from hk_rl_env.config import InstanceConfig
from hk_rl_env.envs.hk_env import HollowKnightEnv
from hk_rl_env.instances import build_env
from hk_rl_env.rl.metrics import MetricsWriter

from .checkpoint import (
    LoadedTrainingCheckpoint,
    load_training_checkpoint,
    save_training_checkpoint,
    training_checkpoint_manager,
)
from .collector import RolloutCollector, RolloutMeasures
from .config import TrainingConfig, TrainingConfigError
from .freeze import ProcessFreezer, build_process_freezer
from .evaluate import ContinuousEvalRunner, EvalResult, EvalRunner
from .monitoring import build_metrics_writer, build_tensorboard_writer
from .policy import BernoulliPolicy
from .ppo import PPOUpdater, UpdateStats
from .rollout import GAEStats, RolloutBuffer
from .tensors import stacked_observation_tensors, to_device

__all__ = ["RolloutReport", "PPOTrainer", "resolve_device", "configure_torch_threads"]


def resolve_device(requested: str = "auto") -> torch.device:
    """Turn a device selector into a device, refusing a device that is not there.

    ``auto`` prefers CUDA when it is genuinely available and otherwise uses CPU.  An explicit
    ``cuda`` is **rejected** rather than silently downgraded: quietly training on a different
    device from the one asked for is the same class of silent substitution the rest of this
    project refuses.
    """
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device 'cuda' was requested but no CUDA device is available; use 'cpu' or "
                "'auto'"
            )
        return torch.device("cuda")
    raise ValueError(f"unknown device {requested!r} (expected auto, cpu or cuda)")


def configure_torch_threads(count: int | None) -> None:
    """Apply an optional CPU thread count before the model is built.

    Inter-op threads can only be set once per process; a later call is ignored rather than
    turning a run into a startup error.
    """
    if count is None:
        return
    torch.set_num_threads(int(count))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # pragma: no cover - already past the first parallel op
        pass


@dataclass
class RolloutReport:
    """One rollout's complete record: what was collected, what was learned, what it cost."""

    rollout_index: int
    policy_version: int
    sampling: RolloutMeasures
    gae: GAEStats
    updates: UpdateStats
    metrics: dict[str, float]
    eval_result: EvalResult | None = None
    checkpoint_path: Path | None = None
    best_checkpoint_path: Path | None = None

    @property
    def accepted_transitions(self) -> int:
        return self.sampling.accepted_transitions

    def as_dict(self) -> dict[str, Any]:
        return {
            "rollout_index": self.rollout_index,
            "policy_version": self.policy_version,
            "sampling": self.sampling.as_dict(),
            "gae": self.gae.as_dict(),
            "updates": self.updates.as_dict(),
            "eval": None if self.eval_result is None else self.eval_result.as_dict(),
            "checkpoint": None if self.checkpoint_path is None else str(self.checkpoint_path),
            "best_checkpoint": (
                None if self.best_checkpoint_path is None else str(self.best_checkpoint_path)
            ),
        }


class PPOTrainer:
    """Drives collection, the PPO update and the bookkeeping around them.

    Construct directly to inject components (tests do), or with :meth:`build` to construct the
    whole thing from an instance configuration and a training configuration (the CLI does).
    """

    def __init__(
        self,
        *,
        policy: BernoulliPolicy,
        collector: RolloutCollector,
        updater: PPOUpdater,
        config: TrainingConfig,
        metrics_writer: MetricsWriter | None = None,
        instance_config: InstanceConfig | None = None,
        eval_runner: EvalRunner | None = None,
        numpy_rng: np.random.Generator | None = None,
        freezer: ProcessFreezer | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        config.validate()
        self.policy = policy
        self.collector = collector
        self.updater = updater
        self.config = config
        self.instance_config = instance_config
        self.eval_runner = eval_runner
        self.clock = clock
        self.numpy_rng = numpy_rng if numpy_rng is not None else np.random.default_rng(config.seed)
        # A configured TensorBoard directory adds one more sink beside the JSONL file.  It
        # is constructed here (not by ``build_metrics_writer``) so its lifetime is tied to
        # this trainer and can be closed, and so a caller-supplied writer stays exactly what
        # the caller supplied.
        self._tensorboard: Any | None = None
        extra_writers: list[Any] = []
        if metrics_writer is None and config.tensorboard_dir:
            self._tensorboard = build_tensorboard_writer(config.tensorboard_dir)
            extra_writers.append(self._tensorboard)
        self.metrics_writer: MetricsWriter = (
            metrics_writer
            if metrics_writer is not None
            else build_metrics_writer(
                path=config.metrics_path, in_memory=True, extra=extra_writers
            )
        )
        self.rollout: RolloutBuffer = collector.buffer
        self.rollout_index = 0
        self.total_transitions = 0
        #: Finished fights this run has logged, across rollouts.  Also the step axis of the
        #: per-fight TensorBoard scalars, so the x-axis is "fight number", not "rollout".
        self.fight_index = 0
        self.fight_wins = 0
        self.fight_boss_hp_decrease = 0.0
        self.best_metric: float | None = None
        self.best_checkpoint_path: Path | None = None
        self.reports: list[RolloutReport] = []
        self._freezer = freezer
        if self._freezer is None and config.freeze_during_update and config.freeze_registry:
            try:
                self._freezer = build_process_freezer(
                    config.freeze_registry, instance_ids=collector.instance_ids
                )
            except OSError as exc:
                raise TrainingConfigError(
                    f"freeze_registry {config.freeze_registry!r} could not be read ({exc}); "
                    "this run asked to freeze its training games during updates, so it will "
                    "not silently train with them running.  Set "
                    "training.freeze_during_update: false to opt out."
                ) from exc
        self._checkpoints = training_checkpoint_manager(
            config.checkpoint_dir, keep_last=config.keep_last_checkpoints
        )

    # ------------------------------------------------------------------ construction
    @classmethod
    def build(
        cls,
        instances: InstanceConfig,
        config: TrainingConfig,
        *,
        model: Any | None = None,
        metrics_writer: MetricsWriter | None = None,
        env_factory: Callable[[Any], HollowKnightEnv] = build_env,
    ) -> "PPOTrainer":
        """Build the whole pipeline: training envs, policy, collector, updater, eval runner.

        Only instances whose role is ``train`` become training environments; ``eval``
        instances are built for the evaluation runner and never contribute a transition to a
        rollout; ``debug`` instances are not built at all (they exist for a human to drive).
        """
        from model import HollowKnightActorCritic

        config.validate_against(instances)
        training_ids = set(config.train_instance_ids(instances))
        train_configs = [c for c in instances.instances if c.instance_id in training_ids]
        _require_one_observation_contract(train_configs)

        if model is None:
            # The architecture comes from the configuration (the encoder switches, entity
            # pooling, attention heads, dropout); its observation contract is the
            # instances' own.
            model_config = config.resolve_model_config(train_configs)
            model = HollowKnightActorCritic(model_config)
        device = resolve_device(config.device)
        configure_torch_threads(config.torch_threads)
        if config.seed is not None:
            torch.manual_seed(config.seed)
        policy = BernoulliPolicy(
            model,
            device=device,
            logit_clamp=config.ppo.logit_clamp,
            mask_noop=config.ppo.mask_noop_distribution,
        )

        envs = [env_factory(c) for c in train_configs]
        collector = RolloutCollector(envs, policy, config=config.sampling)
        updater = PPOUpdater(policy, config=config.ppo, seed=config.seed)

        eval_device = None
        if config.eval.device is not None:
            eval_device = resolve_device(config.eval.device)
        elif device.type == "cuda":
            # Keep the monitoring window off the training GPU; the batcher is the only CUDA
            # caller during collection.
            eval_device = torch.device("cpu")

        eval_runner = None
        if config.eval.enabled:
            eval_ids = set(config.eval_instance_ids(instances))
            eval_envs = [
                env_factory(c) for c in instances.instances if c.instance_id in eval_ids
            ]
            if config.eval.continuous:
                eval_runner = ContinuousEvalRunner(
                    eval_envs, policy, config=config.eval, device=eval_device
                )
            else:
                eval_runner = EvalRunner(eval_envs, policy, config=config.eval)

        return cls(
            policy=policy,
            collector=collector,
            updater=updater,
            config=config,
            metrics_writer=metrics_writer,
            instance_config=instances,
            eval_runner=eval_runner,
        )

    # ------------------------------------------------------------------ the loop
    def train(
        self,
        *,
        rollouts: int | None = None,
        on_report: Callable[[RolloutReport], None] | None = None,
    ) -> list[RolloutReport]:
        """Run ``rollouts`` further rollouts (default: the configured total, minus any done).

        ``on_report`` is called with each rollout's report as soon as it is complete.  It is
        what a command line uses to print one progress line per rollout: the trainer itself
        never writes to stdout, so library use and tests stay silent.
        """
        remaining = (
            self.config.total_rollouts - self.rollout_index if rollouts is None else int(rollouts)
        )
        if remaining <= 0:
            return []
        produced: list[RolloutReport] = []
        try:
            for _ in range(remaining):
                report = self.run_rollout()
                produced.append(report)
                if on_report is not None:
                    on_report(report)
        finally:
            self.close_rollout_state()
        return produced

    def run_rollout(self, *, rollout_index: int | None = None) -> RolloutReport:
        """One complete sampling phase plus its PPO update."""
        index = self.rollout_index if rollout_index is None else int(rollout_index)
        # A continuous eval runner owns its own thread(s); starting it here puts the window
        # into its fight immediately and is idempotent.  A pass-based runner has nothing to
        # start.
        if self.eval_runner is not None:
            self.eval_runner.start()
        # Collection runs with dropout off, so the ``old_log_prob`` stored with every action
        # is a deterministic function of the weights that produced it -- the reference point
        # the importance ratio is measured against.  The update below puts the model back in
        # training mode.
        self.policy.set_training_mode(False)
        self.collector.begin_rollout()
        sampling = self.collector.collect(rollout_index=index)
        self.rollout_index = index + 1
        self.total_transitions += sampling.accepted_transitions
        self._record_fights(sampling)

        # The training games have nothing to contribute until the next rollout, and letting
        # them run would advance the fight while the weights change.  Freeze only the training
        # processes: eval instances are independent -- a continuous runner keeps fighting
        # through the update, and a pass-based one runs inside this window.  The ``finally``
        # resumes on a failed update too; the next rollout's reset needs a running game.
        self._freeze_games()
        try:
            self._set_bootstrap_values()
            gae = self.rollout.compute_gae(
                gamma=self.config.ppo.gamma,
                gae_lambda=self.config.ppo.gae_lambda,
                bootstrap_on_truncation=self.config.ppo.bootstrap_on_truncation,
                bootstrap_on_boundary=self.config.ppo.bootstrap_on_boundary,
                normalize_advantages=self.config.ppo.normalize_advantages,
                advantage_epsilon=self.config.ppo.advantage_epsilon,
            )
            updates = self.updater.update(self.rollout)
            self.policy.publish()
            if self.eval_runner is not None:
                # A continuous runner reads a private copy; refresh it once per published
                # update, never while the update is mutating the live model.
                self.eval_runner.sync_policy(self.policy.model)

            metrics = self._assemble_metrics(index, sampling, gae, updates)
            eval_result = self._run_eval_if_due(metrics)
            checkpoint_path = self._checkpoint_if_due(metrics)
            best_path = None
            if eval_result is not None:
                best_path = self._save_best_if_improved(eval_result)

            if index % self.config.log_interval == 0:
                self.metrics_writer.log(metrics, step=index)
        finally:
            self._resume_games()

        report = RolloutReport(
            rollout_index=index,
            policy_version=sampling.policy_version,
            sampling=sampling,
            gae=gae,
            updates=updates,
            metrics=metrics,
            eval_result=eval_result,
            checkpoint_path=checkpoint_path,
            best_checkpoint_path=best_path,
        )
        self.reports.append(report)
        self.rollout.clear()
        return report

    # ------------------------------------------------------------------ pieces
    def _set_bootstrap_values(self) -> None:
        """``V(next_obs)`` for truncated (and, when enabled, rollout-boundary) rows.

        When ``bootstrap_on_boundary`` is off, the discarded final observation of a forced
        reset is not in this set by construction, so this pass never reads it.  When on,
        unfinished rollout boundaries bootstrap from their real ``next_obs`` so long fights
        that continue across rollouts are not scored as zero-value deaths.
        """
        if not self.config.ppo.bootstrap_on_truncation and not self.config.ppo.bootstrap_on_boundary:
            self.rollout.set_bootstrap_values({})
            return
        rows = self.rollout.rows_needing_bootstrap(
            enabled=self.config.ppo.bootstrap_on_truncation,
            include_boundary=self.config.ppo.bootstrap_on_boundary,
        )
        if not rows:
            self.rollout.set_bootstrap_values({})
            return
        transitions = self.rollout.transitions
        tensors = to_device(
            stacked_observation_tensors(
                [transitions[index].next_obs for index in rows],
                keys=self.policy.required_keys,
            ),
            self.policy.device,
        )
        hidden = None
        if getattr(self.policy, "is_recurrent", False):
            states = self.rollout.hidden_out_for(rows)
            if states is not None:
                hidden = torch.as_tensor(
                    states, dtype=torch.float32, device=self.policy.device
                )
        try:
            values = self.policy.values(tensors, hidden=hidden)
        except Exception as exc:  # noqa: BLE001 - surfaced with the rows that caused it
            raise RuntimeError(
                f"could not evaluate the critic on the next observation of truncated "
                f"transition rows {rows[:8]}{'...' if len(rows) > 8 else ''}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        self.rollout.set_bootstrap_values(
            {row: float(values[position]) for position, row in enumerate(rows)}
        )

    def _freeze_games(self) -> None:
        if self._freezer is not None:
            self._freezer.freeze()

    def _resume_games(self) -> None:
        if self._freezer is not None:
            self._freezer.resume()

    @property
    def freezer(self) -> ProcessFreezer | None:
        """The freeze controller, or ``None`` when this run has nothing to freeze."""
        return self._freezer

    def _record_fights(self, sampling: RolloutMeasures) -> None:
        """Advance the run-level fight counters and stream each finished fight to TensorBoard.

        One point per fight, stepped by the run's fight ordinal (not the rollout index), so
        ``fight/win`` reads as a 0/1 sequence and ``fight/boss_hp_decrease`` as the boss HP
        removed by that attempt.  The counters survive a checkpoint, so a resumed run keeps
        one continuous series rather than restarting the axis.
        """
        for episode in sampling.episodes:
            self.fight_index += 1
            self.fight_wins += int(bool(episode.boss_defeated))
            self.fight_boss_hp_decrease += float(episode.boss_hp_decrease)
            if self._tensorboard is not None:
                self._tensorboard.log(
                    {
                        "fight/win": 1.0 if episode.boss_defeated else 0.0,
                        "fight/boss_hp_decrease": float(episode.boss_hp_decrease),
                        "fight/decisions": float(episode.decisions),
                    },
                    step=self.fight_index,
                )

    def _assemble_metrics(
        self,
        index: int,
        sampling: RolloutMeasures,
        gae: GAEStats,
        updates: UpdateStats,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        metrics.update(sampling.as_metrics(prefix="sampling/"))
        metrics.update(sampling.episode_metrics(prefix="episode/"))
        metrics.update(sampling.reward_metrics(prefix="reward/"))
        metrics.update({f"gae/{key}": float(value) for key, value in gae.as_dict().items()})
        metrics.update(updates.as_metrics(prefix="ppo/"))
        metrics.update(
            {
                "train/rollout": float(index),
                "train/total_transitions": float(self.total_transitions),
                "train/updates_applied": float(self.updater.updates_applied),
                "train/policy_version": float(sampling.policy_version),
                "train/rollout_instances": float(len(sampling.instances)),
                # Run-level fight totals, so a chart shows the whole session and not just
                # this rollout.  Per-fight points are emitted by ``_record_fights``.
                "fight/finished_total": float(self.fight_index),
                "fight/wins_total": float(self.fight_wins),
                "fight/win_rate_running": (
                    self.fight_wins / self.fight_index if self.fight_index else 0.0
                ),
                "fight/mean_boss_hp_decrease_running": (
                    self.fight_boss_hp_decrease / self.fight_index if self.fight_index else 0.0
                ),
            }
        )
        return metrics

    def _run_eval_if_due(self, metrics: dict[str, float]) -> EvalResult | None:
        if self.eval_runner is None or not self.config.eval.enabled:
            return None
        interval = self.config.eval.interval_updates
        if self.updater.updates_applied % interval != 0:
            return None
        result = self.eval_runner.collect(updates=self.updater.updates_applied)
        metrics.update(result.as_metrics(prefix="eval/"))
        return result

    def _checkpoint_if_due(self, metrics: Mapping[str, float]) -> Path | None:
        interval = self.config.checkpoint_interval
        due = interval > 0 and (self.rollout_index % interval == 0)
        final = self.rollout_index >= self.config.total_rollouts
        if not (due or final):
            return None
        return self.save_checkpoint(metrics=metrics)

    def _save_best_if_improved(self, result: EvalResult) -> Path | None:
        if not self.config.eval.save_best:
            return None
        value = result.metric(self.config.eval.best_metric)
        if value is None:
            return None
        if self.best_metric is not None and not value > self.best_metric:
            return None
        self.best_metric = float(value)
        path = Path(self.config.checkpoint_dir) / "best.npz"
        self.best_checkpoint_path = self.save_checkpoint(path=path)
        return self.best_checkpoint_path

    # ------------------------------------------------------------------ checkpoints
    def save_checkpoint(
        self,
        *,
        path: str | Path | None = None,
        metrics: Mapping[str, float] | None = None,
    ) -> Path:
        """Write a complete training checkpoint (model, optimiser, counters, RNG).

        Writing to the numbered rotation prunes whatever falls outside
        ``keep_last_checkpoints``; an explicit ``path`` (the ``best`` checkpoint) is left out
        of the rotation on purpose, so a good run is not deleted by a later ordinary save.
        """
        numbered = path is None
        target = path if path is not None else self._checkpoints.path_for(self.rollout_index)
        written = save_training_checkpoint(
            target,
            model=self.policy.model,
            optimizer=self.updater.optimizer,
            training_config=self.config,
            rollout_index=self.rollout_index,
            policy_version=self.policy.policy_version,
            updates_applied=self.updater.updates_applied,
            total_transitions=self.total_transitions,
            instances=self.instance_config,
            metrics=metrics,
            numpy_rng=self.numpy_rng,
            torch_rng=torch.get_rng_state(),
            best_metric=self.best_metric,
            extra_meta={
                "fight_index": int(self.fight_index),
                "fight_wins": int(self.fight_wins),
                "fight_boss_hp_decrease": float(self.fight_boss_hp_decrease),
            },
        )
        if numbered:
            self._checkpoints.prune()
        return written

    def load_checkpoint(self, path: str | Path, *, restore_rng: bool = True) -> LoadedTrainingCheckpoint:
        """Resume: restore weights, optimiser state, counters, the policy version and the RNG.

        The policy version is restored too, so a resumed run does not re-issue version numbers
        a previous run already published -- a rollout's recorded version stays meaningful
        across a restart.
        """
        loaded = load_training_checkpoint(
            path,
            model=self.policy.model,
            optimizer=self.updater.optimizer,
            device=self.policy.device,
            restore_torch_rng=restore_rng,
        )
        self.rollout_index = loaded.rollout_index
        self.total_transitions = loaded.total_transitions
        self.updater.updates_applied = loaded.updates_applied
        self.best_metric = loaded.best_metric
        # Fight counters are additive metadata: a checkpoint written before they existed
        # restores as zero, which only means its TensorBoard fight axis restarts at 1.
        self.fight_index = int(loaded.meta.get("fight_index", 0))
        self.fight_wins = int(loaded.meta.get("fight_wins", 0))
        self.fight_boss_hp_decrease = float(loaded.meta.get("fight_boss_hp_decrease", 0.0))
        self.policy.policy_version = loaded.policy_version
        state = loaded.meta.get("numpy_rng_state")
        if restore_rng and isinstance(state, Mapping):
            try:
                self.numpy_rng.bit_generator.state = dict(state)
            except (TypeError, ValueError):  # pragma: no cover - defensive
                pass
        return loaded

    # ------------------------------------------------------------------ teardown
    def close_rollout_state(self) -> None:
        """Resume a frozen game, flush the metrics sinks, then close the environments."""
        self._resume_games()
        for writer in _writers(self.metrics_writer):
            flush = getattr(writer, "flush", None)
            if callable(flush):
                flush()
        if self._tensorboard is not None:
            self._tensorboard.close()
            self._tensorboard = None
        self.collector.close()
        if self.eval_runner is not None:
            self.eval_runner.close()

    def __enter__(self) -> "PPOTrainer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close_rollout_state()


def _writers(writer: MetricsWriter) -> Sequence[MetricsWriter]:
    inner = getattr(writer, "writers", None)
    return list(inner) if isinstance(inner, Sequence) else [writer]


def _require_one_observation_contract(configs: Sequence[Any]) -> None:
    """Every training instance must emit the same observation contract.

    One rollout holds one model's inputs, and the model's required keys, feature widths and
    categorical vocabularies all derive from the observation configuration.  Two training
    instances configured against different contracts could not share a rollout, so this is an
    error at build time rather than a shape clash mid-rollout.
    """
    first = configs[0]
    for other in configs[1:]:
        if other.observation != first.observation:
            raise ValueError(
                f"training instances {first.instance_id!r} and {other.instance_id!r} are "
                "configured against different observation contracts; one rollout can only "
                "hold one model's inputs"
            )
