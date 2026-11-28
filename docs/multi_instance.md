# Multiple live instances on one Windows host

This is the operational guide for running two or more real Hollow Knight processes under
one Windows user, with each process writing its own state stream and listening on its own
action endpoint.  It does **not** change PPO, GAE, the model, the reward manager or the
observation schema.

---

## 1. Why a directory junction is required

Hollow Knight's Unity player enforces **one instance per executable path**.  The check is
baked into `UnityPlayer.dll` (`forceSingleInstance`; the mutex name contains
`-SingleInstanceMutex-`).  A second launch of the same `Hollow Knight.exe` path exits before
any mod loads — it produces no `ModLog` line, no state file and no listener, which looks
exactly like "the observer did not run".

The working workaround, tested live with two processes, is a **Windows directory junction**
to the same installation:

```text
E:\PythonProjects\HK_RL\runs\live\roots\instance_002
    -> E:\Games\Hollow Knight V 1.5.78.11833\hollow_knight\Hollow Knight
```

The second process is launched as `...\instance_002\Hollow Knight.exe`, so its executable
path differs and Unity's mutex does not collide.  `Application.persistentDataPath` is
**unchanged** (it is derived from the company/product name), which is why the per-instance
state file names are still required.

`scripts/launch_live_instances.py` creates the junctions under `<run-dir>/roots/<instance>`
and owns them.  The first instance uses the real installation path.  `--no-junction` is
available for a single-instance launch only.

---

## 2. Per-process configuration

Each game process is told which config to use by one environment variable:

```text
HKRL_INSTANCE_CONFIG = <absolute path to that instance's JSON>
```

Both game-side mods read the same file; each ignores the other's keys:

| key | read by | meaning |
|---|---|---|
| `instance_id` | both | unique id; the receiver discards commands stamped with another id |
| `state_directory` | both | absolute output directory; unset keeps `Application.persistentDataPath` |
| `state_file_name` | HKRLEnvV2 | JSONL stream, under `state_directory` |
| `discovery_file_name` | HKRLEnvV2 | debug-only F7 discovery log |
| `diagnostics_file_name` | HKRLEnvV2 | append-only state diagnostics |
| `receiver_diagnostics_file_name` | HKRLReceiver | append-only receiver diagnostics |
| `host`, `port` | HKRLReceiver | TCP listen endpoint |
| `enabled` | HKRLReceiver | starts or disables the listener |
| `statue_catalog_file_name` | HKRLReceiver | per-instance `GG_*` scene catalogue |
| `save_slot` | HKRLReceiver | optional slot (0 = `user.dat`, 1..4 = `userN.dat`) |
| `auto_load_save` | HKRLReceiver | load `save_slot` from the title screen (no keystrokes) |

All file-name fields must be bare names.  They are resolved under `state_directory` when
it is set, otherwise under `Application.persistentDataPath`; a file name that contains a
path is rejected.  `HKRL_STATE_DIR` is the environment fallback when the key is absent, so
a process launched without a per-instance config can still be redirected.

**Backward compatibility.**  With `HKRL_INSTANCE_CONFIG` unset, the old behavior is
unchanged: `<persistentDataPath>/rl_state.jsonl`, instance `hollow_knight_0`, and
`Mods/HKRLReceiver/HKRLReceiver.json` (port 8765 by default on this install).  When the
variable *is* set, a missing or invalid file is fatal for that process — it never falls
back to the shared default file or port.

Example (`runs/live/instances/instance_002.json`):

```json
{
  "instance_id": "instance_002",
  "state_directory": "E:\\PythonProjects\\HK_RL\\runs\\live\\state",
  "state_file_name": "rl_state_instance_002.jsonl",
  "discovery_file_name": "rl_discovery_instance_002.log",
  "diagnostics_file_name": "hk_rl_diagnostics_instance_002.log",
  "receiver_diagnostics_file_name": "hk_rl_receiver_diag_instance_002.log",
  "host": "127.0.0.1",
  "port": 18002,
  "enabled": true,
  "statue_catalog_file_name": "hk_rl_statues_instance_002.json",
  "save_slot": 4,
  "auto_load_save": true
}
```

---

## 3. Launcher

```bash
python scripts/launch_live_instances.py --boss absolute_radiance --instances 2 \
    --base-port 18001 --run-dir runs/live \
    --game-exe "E:\Games\Hollow Knight V 1.5.78.11833\hollow_knight\Hollow Knight\Hollow Knight.exe"
```

It:

1. allocates `instance_001..instance_00N`, state files, diagnostics files, statue catalogues
   and ports (`base-port + offset`);
2. detects the newest primary save (`user.dat` / `userN.dat`) and sets `save_slot` +
   `auto_load_save` (override with `--save-slot N`, disable with `--no-auto-load`);
3. writes `runs/live/instances/<id>.json` and `runs/live/instances.json` (with PIDs);
4. creates one junction per instance after the first, under `runs/live/roots/<id>`;
5. launches each process with its own `HKRL_INSTANCE_CONFIG`;
6. with `--boss`/`--template`, writes a matching `runs/live/train.yaml` (live mode, one
   state path and endpoint per instance).

By default only the **first** instance gets a rendered window.  Every other process is
started with `-batchmode -nographics`, so it creates no window and never initializes a
graphics device; its Unity player log is written to `<run>/logs/<instance>.log` (absolute,
because the child's working directory is its junction root).  `--render first|all|none`
selects the policy (`all` is the old, all-windowed behaviour).  Headless instances still
need their own junction: Unity's single-instance mutex is keyed on the executable path, not
on a window.  Nothing about observations changes -- the producer still samples at 40 Hz
from game state, and actions still arrive over the socket.

`-batchmode -nographics` is the only combination that truly stops rendering.  If a headless
instance cannot start on this build, `live_launch.py` says so after the readiness timeout
and names its player log; relaunch with `--render all` in a fresh run directory to fall
back to the old behaviour.

#### The window is the evaluation instance

The rendered window shows the boss fight a human watches, so it takes the `eval` role first:
with `--eval-instances N` the first N rendered processes are eval instances, and any remaining
ones come from the headless processes in order.  `live_launch.py` and
`launch_live_instances.py` default to one eval instance whenever two or more processes are
launched, so the standard `--instances 2` run is *one headless trainer plus one windowed
evaluator*; `--eval-instances 0` trains on the window too, and `--instances 1` has no choice
but to train (an eval-only run would leave nothing to learn from).

That window is therefore driven differently from the training processes:

* **No exploration** -- it uses the eval block's `deterministic` action (the argmax of each
  Bernoulli, `true` by default and in every shipped config), not a sample.
* **No training data** -- it is not a collector worker, so none of its transitions reach the
  rollout buffer, and it is excluded from the score/GAE pass.
* **Fights continuously** -- the launcher writes `eval.continuous: true` for a rendered eval
  instance.  A dedicated thread per eval instance drives the deterministic policy, resets on
  the same terminal conditions a training instance uses (player damage, death, the step
  budget), and starts the next fight immediately.  `interval_updates` only sets how often its
  counters are logged.
* **Not touched by the update** -- training never resets or pauses it, and it is not suspended
  while the PPO update runs.  It reads a private copy of the policy refreshed after each
  published update, so the window shows the last published weights and never races the update.
  Held buttons are released when the runner stops.

A headless eval instance (no window) keeps the pass-based shape: `eval.steps` decisions every
`eval.interval_updates` updates.

#### Game speed: the headless instances run at 3x

Nobody watches a windowless process, so those processes play the fight three times as fast.
`--time-scale` (default `3`) is written into each headless instance's mod config as
`time_scale`; the receiver holds `Time.timeScale` at that value on every frame it is in a
gameplay scene that is not paused -- the observer's own sampling condition -- and restores
`1` when it stops.  A rendered instance stays at `1` so its window is watchable, and
`--render none` speeds up every instance.  The per-frame re-application is what makes it
stick: the game resets `Time.timeScale` itself (pause, hitstop, scene transitions) and a
one-shot assignment would be undone within a second.

The training side has to follow, and the launcher does it: the same number is written into
that instance's `episode.game_speed`, because `decisions_per_second` is a rate per **game**
second.  `game_speed: 3` with `decisions_per_second: 9` means the environment decides every
1/27 s of the producer's clock -- every 1/9 s of fight -- so the policy takes the same number
of decisions per unit of fighting and only wall-clock time shrinks.  A rollout's
`target_transitions` are therefore reached in about a third of the time.

Two consequences worth knowing:

* The producer samples on **game** time (`StateObserver` accumulates `Time.deltaTime`), so a
  3x game writes about three times as many lines per second of clock and the *same* number
  per second of fight -- about 28 rather than 35, because the 0.025 s grid lands on one
  frame in three.  27 decisions/s therefore have about three samples each to work from, and
  the frame a decision acts on is at most ~36 ms of fight old (against ~28 ms at 1x).  The
  cost is I/O: three times the JSON per wall-clock second, the same per fight.
* `time_scale` and `game_speed` are one number in two files.  A mismatch silently changes
  the pace by that factor (a 3x game with `game_speed: 1` decides a third as often per unit
  of fight).  Both are written from the same `--time-scale`, so a launcher-made run cannot
  drift; a hand-written instance config must set both.

Useful flags: `--no-launch` (write and validate only), `--save-slot`, `--no-auto-load`,
`--no-junction` (single instance), `--skip-port-check`, `--wait`,
`--render {first,all,none}`, `--time-scale N` (1 disables the speed-up).

Then train against the generated configuration:

```bash
python -m training.cli train --config runs/live/train.yaml
```

For the common flow, two wrappers keep launch and training separate.  ``live_launch.py``
adds a fresh ``runs/live_auto/run_<stamp>/`` directory, automatic ports and a readiness
wait; ``live_train.py`` defaults to the newest such run and refuses to start while a
recorded game process is down or its state file has stopped advancing:

```bash
python scripts/live_launch.py --instances 2
python scripts/live_train.py --rollouts 1
```

``live_train.py --run <dir>`` picks a specific run, and ``--config <yaml>`` trains from an
arbitrary configuration without the game-side pre-check.  The low-level launcher
(``launch_live_instances.py``) remains the tool that writes explicit ids and ports.  Live
templates set ``training.device: cuda`` and ``sampling.batch_inference: true``: one inference
thread batches every ready worker into one CUDA forward (``sampling/inference/*`` reports the
batch size, forward/wait time and fallbacks), so the seven workers do not each open their own
CUDA call.  The continuous eval runner's private copy runs on the CPU (``eval.device: cpu``) so
the monitoring window does not open a second CUDA stream.  ``live_eval.py --device cpu`` remains
available for inference-only CPU runs.

``live_eval.py`` loads a checkpoint and drives the run's ``eval``-role instance without a
training update.  It uses the same ``ContinuousEvalRunner`` as training, so the deterministic
policy keeps fighting, resets at every terminal condition, and (with a GRU) starts each fight
from a fresh hidden state.  It defaults to the newest run and the latest numbered checkpoint:

```bash
python scripts/live_eval.py --run runs/live_auto/run_x \
    --checkpoint runs/live_auto/run_x/checkpoints/ckpt_00000100.npz
```

``--instance ID`` selects an instance explicitly, ``--config <yaml>`` skips the game-side
readiness check, ``--seconds N`` bounds the run, and ``--close-games`` closes the run's
processes on exit.  It never writes a rollout and never freezes a game.

#### Long runs: recycle the games

A game process is not designed to run for thousands of scene reloads in one session.  Its
loaded-object count and committed memory grow, and every reset pays for it in
``UnloadUnusedAssets``: over one 8.5-hour live session, median direct reloads drifted from
**1.0 s to 7.0 s** and statue entries from **0.6 s to 9.7 s**, and one statue wave crossed the
receiver's 20 s budget and came back as ``fight_never_started``.  The host was also at its
commit limit (8 games x ~4 GB on 32 GB, ~2 GB free), so the mark phase paged.  The last measured
run was worse than this section previously documented: **500 rollouts, ~3,533 resets per
training instance, mean 3.62 s, reset time 53.6% of uptime**, and the reset median drifted
from **0.94 s to 6.02 s**.  The leak is inside the game's asset/memory lifecycle; the mod
cannot free it, so the complete mitigation is to replace the process.

``live_train.py`` does that **by default every 20 rollouts**.  It trains in chunks, closes the
game processes between chunks, relaunches them from the run's ``instances.json`` (same configs,
state files, ports and junctions), waits for **new** frames, and resumes training from the
chunk's final checkpoint.  The model, optimiser, counters and best metric carry across chunks;
only the processes are new.  The games are recycled once before the first chunk too, which also
recovers instances a previous chunk lost.  After each chunk it reads the receiver's recent reset
durations; if their median exceeds ``--recycle-reset-over`` (default **2.0 s**), it halves the
next chunk (down to five rollouts), so a faster-than-expected drift is caught sooner.  A fresh
process takes reset duration back to ~1 s, so 20-rollout chunks keep resets near the fast path.

```bash
# recycling is on by default (20 rollouts); --rollouts comes from the config if omitted
python scripts/live_train.py --run runs/live_auto/run_x

# tune or disable
python scripts/live_train.py --run runs/live_auto/run_x --recycle-every 50
python scripts/live_train.py --run runs/live_auto/run_x --recycle-every 0
```

``--rollouts`` is the absolute total for the run (the config's ``training.total_rollouts`` is
used when omitted with recycling) and ``--game-exe`` overrides the executable used for the
relaunch.  Recycling closes and reopens the rendered window.  Readiness is judged by each state
file's modification time, not its size: the producer clears a state file at a fight boundary, so
a replacement process can legitimately write fewer bytes than the old file held.  The registry
is rewritten with the new pids, so the update freezer suspends the right processes.

The receiver also skips the Godhome transition prefab/loading visualization and hides the
persistent camera-fade renderers on a reset (the white wipe), while keeping the real scene
load; the arena still owns the entry and sets ``HasTransitionedIn``.  The previous receiver
DLL is kept beside the installed one as ``HKRLReceiver.dll.before-no-flash`` /
``HKRLReceiver.dll.before-fade-hide``.

`reset()` in the generated config restarts the configured fight; `save_slot` only gets the
process out of the title screen and into `GG_Workshop`/the saved scene.

Because of that split, ``live_launch.py`` refuses to write a live run without a fight reset.
A template or boss folder written for mock use legitimately carries ``reset.enabled: false``;
converted to live unchanged it would train in ``GG_Workshop`` forever, with no fight and no
boss.  Name the scene when the template does not:

```bash
python scripts/live_launch.py --boss hornet_boss_1 --boss-scene GG_Hornet_1
```

``scripts/list_bosses.py`` prints the valid names (it needs a running game).  ``--no-reset`` is
the explicit opt-out for a run that really wants to observe the current scene.  ``live_train.py``
applies the same rule to an existing ``--run``/``--config`` and names the file that would not
enter a fight; ``--allow-no-reset`` overrides it.

The generated training block also sets ``freeze_during_update: true`` and points
``freeze_registry`` at the run's ``instances.json``.  During each PPO update the training game
processes are suspended and then resumed before the next rollout, so the fight does not advance
while the weights change.  Eval processes are not suspended.  A run that must keep watching the
games during updates can set ``freeze_during_update: false``.

---

## 4. Auto-loading a save without keystrokes

The receiver's `ReceiverRunner` hosts a coroutine that, when `auto_load_save` is true:

1. waits for the title screen (`GameManager.instance.ui` and `inputHandler` present);
2. checks `Platform.Current.IsSaveSlotInUse(slot)`;
3. calls the game's own `GameManager.LoadGameFromUI(slot)` (menu cleanup + `LoadGame` +
   `ContinueGame`);
4. if that path throws, falls back to `LoadGame(slot, callback)` + `ContinueGame()`;
5. waits for `HeroController.instance != null && GameManager.IsGameplayScene()` and logs
   the scene.

No OS keystrokes, no simulated menu input, no fabricated state.  If the slot is empty or
invalid, it logs and leaves the menu alone.

---

## 5. Diagnostics

Two append-only files per instance, both with `t=`, `pid=`, `instance=` on every line:

* `hk_rl_diagnostics_<id>.log` — HKRLEnvV2.  Startup (config path, persistentDataPath,
  output directory, state/discovery/diagnostics paths, writer success/failure) and a
  summary every 3 s:
  `updates`, `samples`, `serialized`, `written`, `write_age_s`, active `scene`,
  `gm`, `hero`, `gameplay`, `paused`, `exceptions`, `last_exception`.  This runs even when
  no frame is sampled, so an empty state file is distinguishable from a dead observer.
* `hk_rl_receiver_diag_<id>.log` — HKRLReceiver.  Config path, endpoint, catalogue,
  listener state, auto-load phases and client connections.

The Modding API's `ModLog.txt` is still a per-user shared file.  A headless instance writes
its Unity player log to `<run>/logs/<instance>.log` instead of the shared `Player.log`; the
windowed instance keeps the ordinary `Player.log`.  `ModLog.txt` entries from different
processes can interleave; the per-instance diagnostics and player logs above are
authoritative.

---

## 6. Clearing the state file at fight boundaries

`HKRLEnvV2`'s `FightOutcomeTracker` emits top-level `boss_defeated: true` and
`player_dead: true` only when the game's own fight-end / death path fired, and **latches**
them until the next fight begins (across the return to `GG_Workshop`, or across a direct
reload of the arena when the reset reloads it in place).  That latch is deliberate: it
is the window in which the Python reader polls the terminal outcome.

The clear therefore happens at the **start of the next fight**, never on the signal frame:

1. a latched outcome arms a pending clear;
2. when a new `BossSceneController` appears, the observer enqueues a clear **before** the
   new fight's first sample;
3. `JsonlWriter` processes a clear marker in queue order: every record enqueued before it
   (the whole previous fight and the workshop latch window) is written, then the file is
   truncated to zero, then the new fight's records follow;
4. `state_file_max_bytes` (default 64 MiB from the launcher, 0 disables) clears as soon as
   the file reaches that size.  It is checked on **every sampled frame**, not only at a
   fight start: the fight-start-only check let an idle `GG_Workshop` session (or a fight
   that was never detected as started) grow without bound — one abandoned session wrote
   ~1 GB against a 64 MiB cap, with `clears=0` in its diagnostics.  A mid-episode clear is
   the same trade-off the fight-end clear already makes: the reader sees a size shrink,
   starts a new generation at offset 0, and keeps reading;
5. `clear_state_on_fight_end` and `state_file_max_bytes` are per-instance config keys.
   The launcher writes both by default.

**Never truncate the file from Python, a shell, or another process while the game is
running.**  `JsonlWriter` holds its own file position; an external truncate would make the
next write seek past the new EOF and create a sparse/corrupt file.  The only safe clear is
the ordered marker handled by the writer thread.

The Python reader detects the truncation (`st_size < offset`), resets its offset and
de-duplication state, and increments `StateEnvelope.generation`.
`HollowKnightEnv._is_newer` now treats a new generation as newer even if `frame_id`
restarted, so a clear (or a game restart) cannot stall the environment.

Diagnostics: a `tag=clear` line records the reason, records and bytes before the clear; the
3-second tick summary now carries `clears=`, `in_file=` and `file_bytes=`.

**Live result (2026-10-20).** Both instances auto-loaded into `GG_Workshop`, then reset into
`GG_Radiance`; the 1 KiB test cap cleared each 20 MB file at the first arena frame
(`reason=size_cap`). After the idle knight died, the next reset cleared with
`reason=player_dead` (29 MB → a fresh file). A Python `JsonlFileStateSource` reading the
same file across the clear detected one truncation, moved from generation 1 to 2 and kept
reading (4,139 frames, health `ok`).

---

## 7. Verification checklist

```bash
# both ports listening
netstat -ano | findstr "18001 18002"

# both streams advancing, with distinct frame counts
python - <<'PY'
import json
from pathlib import Path
run = sorted(Path("runs/live_auto").glob("run_*"))[-1]
for n in ("rl_state_instance_001.jsonl", "rl_state_instance_002.jsonl"):
    lines = (run / "state" / n).read_text(errors="replace").splitlines()
    print(n, len(lines), json.loads(lines[-1])["frame_id"])
PY

# diagnostics: gameplay=True, hero=True, distinct PIDs
grep "tag=tick" runs/live_auto/run_*/state/hk_rl_diagnostics_instance_00*.log
```

State, discovery, diagnostics and statue catalogues are written to `<run>/state/`, so a
run directory contains everything it produced.  Deleting an old run directory therefore
deletes its state too.  `scripts/live_launch.py` prunes state files from all but the newest
`--keep-runs` runs (default 5) before each launch; for a manual sweep, run
`python scripts/prune_state.py` (dry run) and then `--apply`.

For a `--render first` run, additionally confirm that exactly one process owns a window and
that the headless instance did load the game rather than silently idling:

```powershell
Get-Process 'Hollow Knight' | Select-Object Id, MainWindowHandle, CPU
Get-Content "<run>\logs\instance_002.log" -Tail 20
```

`MainWindowHandle` must be non-zero for `instance_001` only.  Both headless and windowed
instances must show `gameplay=True` in their `tag=tick` lines, and a manual live probe should
move the knight through a headless instance's endpoint -- frame flow alone does not prove
that injected input reaches the hero.

Action routing: a client stamped `instance_001` connected to `18002` receives no ack (the
receiver discards foreign ids); the correct pairing receives
`received → accepted → completed`.

---

## 8. Limitations

* **Shared save file.** Both processes load the same `userN.dat`. Loading is read-only, but
  the game may save on quit/bench; two processes writing the same slot is last-writer-wins.
  Use different save slots for long independent runs.
* **Shared Modding log.** `ModLog.txt` is per-user; a headless instance's Unity log lives
  under `<run>/logs/` and the windowed one keeps `Player.log`.  Only the per-instance
  diagnostics, player logs and state files are isolated.
* **No GPU rendering for extra instances.** With the default `--render first`, only one
  process initializes a graphics device.  CPU and audio are still per process, and a
  headless process keeps running the game loop (it is not throttled by vsync).
* **Headless is not independently benchmarked.** `-batchmode -nographics` still needs the
  live checklist above on this build: mod loading, InControl, save auto-load and the fight
  reset have not been exercised in a windowless process.  The readiness wait catches a
  process that never produces frames; it cannot catch a frame that is produced with empty
  entity lists, hence the explicit observation comparison in the checklist.
* **Junction dependency.** The two-instance workaround relies on a directory junction and a
  distinct launch path.  VMs and separate Windows users are not used.
* **State volume.** The producer writes all terrain rectangles (~8 KB/frame at ~35 frames/s,
  ~160–220 KB/s per instance) until a fight boundary.  A sped-up instance writes at the same
  rate per second of clock, so a fight of the same length produces a third as many lines --
  the speed-up does not add I/O.  With the per-fight clear the file is bounded by one fight
  (or the 64 MiB cap at the next fight start); an abandoned fight with no terminal is
  cleared only by that cap.  Enough disk space for one fight is still required.
* **Scale.** Two processes were verified live.  More processes share the same CPU and audio
  device; with `--render first` only the visible one uses the GPU.  They are not
  independently benchmarked.
* **Menu/paused gating is intentional.** No state is emitted on `Menu_Title` or while
  paused; the diagnostics report `gameplay=False` rather than fabricating a frame.
