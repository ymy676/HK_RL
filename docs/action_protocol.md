# Action protocol and action semantics

Two things are deliberately separated here:

* **what an action is** — `hk_rl_env/action/spec.py`. Buttons, semantics.
  No transport, no key binding, no game API.
* **how a command travels** — `protocol.py` (the wire format), `client.py` (lifecycle,
  retries, timeouts, routing), `transports.py` (the carrier).

The authoritative action layout is printed by:

```
python -m hk_rl_env.cli describe-actions
```

---

## 1. Action space

`spaces.MultiBinary(9)`. One action is a length-9 vector of `0`/`1`: eight independent
binary keys plus one explicit noop mask, in this order:

| bit | button | default input | evidence |
|---|---|---|---|
| 0 | `left` | `a` | OC_STORM sends exactly these keys for those directions |
| 1 | `right` | `d` | " |
| 2 | `up` | `w` | " |
| 3 | `down` | `s` | " |
| 4 | `jump` | **unbound** | see below |
| 5 | `dash` | **unbound** | " |
| 6 | `attack` | **unbound** | " |
| 7 | `spell` | **unbound** | " |
| 8 | `noop` | — | not a button: a **mask**, see below |

A `1` means "hold this button"; a `0` means "release it". A command carries the **complete
desired button state**, so a button set to `1` stays held until a later command sends `0`
for it. Any subset of the eight keys may be set at once, so the key bits alone give 256
combinations.

**The noop slot.** Bit 8 is not a button. When it is set, *nothing* is held, whatever the
other eight bits say — it masks them. The rule is applied identically on both ends
(`hk_rl_env.action.spec.button_names` and the receiver's `Buttons.FromVector`), so the
`buttons` list Python sends and the held state the game applies can never disagree. It
exists so "do nothing" is a choice the policy can make on purpose instead of only as an
emergent all-zeros vector; an all-zeros vector means the same thing and is handled the
same way downstream (including the `noop_reward` reward term).

This is the representation the authorised reference project uses. OC_STORM drives the
game with the eight independent keys `w`/`a`/`s`/`d`/`j`/`k`/`l`/`i` through
`IndependentActionSpace` (`envs/hollow_knight/env_wrapper.py`), and the environment keeps
that shape rather than discretising it into a hand-written table. Nothing the game
accepts is unrepresentable — a moving jump-attack, a spell while airborne, or any other
combination is just the corresponding set of bits.

The bit order is the environment's own: movement first, then combat. OC_STORM's own
`w`/`a`/`s`/`d`/`j`/`k`/`l`/`i` order would place jump/dash/attack/spell in an order its
sources do not pin down, so it is not adopted.

Notes on the table:

* Only original-Hollow-Knight mechanics appear. Nothing from Silksong (clawline, silk
  skills, needle variants, tools) is represented.
* A no-op is either the all-zero vector or the `noop` slot set — both hold nothing, and
  under level semantics both release everything.

### Holding semantics

Input is **level-based**, not timed. A command sets the held button state, and that state
persists until a later command replaces it or a `release` clears it. There is no duration
and no auto-release: releasing a button means sending a vector with that bit clear.

This is how the reference project drives the game — OC_STORM presses and releases keys and
holds them between steps — and it is the natural fit for a stepped environment, where the
agent decides at every step which buttons should be down. One consequence is worth stating
plainly: if the agent stops sending commands while a button is held, that button stays
held. `release_all()` on episode end and on `close()` is the explicit escape.

### Buttons versus inputs

The vector is resolved into `buttons` (semantic tokens) and `inputs` (the game-side input
names they translate to) via `ActionConfig.button_bindings`:

* `left`/`right`/`up`/`down` → `a`/`d`/`w`/`s` by default: OC_STORM sends exactly these
  keys for those directions.
* `jump`/`dash`/`attack`/`spell` are **unbound** by default. OC_STORM also sends
  `j`/`k`/`l`/`i`, and its own code labels `j` as attack and `i` as spell, but that is
  OC_STORM's custom keyboard remap for its rig rather than Hollow Knight's own bindings.
  Adopting it would bake one researcher's key layout into the environment, so the tokens
  are left unbound.

An unbound token is passed through as-is, so a receiver sees the intent and applies its
own binding. The default table and bindings are printed by `describe-actions`.

### Action masks

`env.action_mask()` returns a list of `0`/`1`, one per button bit. This is an **action**
mask, distinct from the observation entity masks. By default every button is selectable.
With `options.mask_unavailable_actions = true`, the dash bit requires `player.can_dash`
and the spell bit requires soul — both labelled UNVERIFIED, since spell cost is game
knowledge the authorised sources do not state.

---

## 2. Wire protocol

**Framing.** Newline-delimited JSON, UTF-8, one message per line, no embedded newlines —
the same shape the mod already uses for state, in the opposite direction.

**Version.** `PROTOCOL_VERSION = 6`. A receiver must reject a message whose version it
does not implement. The client rejects any inbound message with an unexpected version.
Version 2 replaced the discrete `action_id`/`action_name` pair with the raw binary
`action` vector; version 3 replaced the timed command (`duration_s`) with level-based
button state; version 4 added the `reset` kind and the `progress` acknowledgment status;
version 5 added `client_session_id` (see below); version 6 added the ninth action slot,
the `noop` mask (the eight key bits keep their indices).

**Client session.** Every client-to-game message carries a `client_session_id`: a value
generated once per Python client process. Request ids are unique only within that session,
so the receiver identifies a request by `(client_session_id, request_id)`. A restarted
Python process begins again at request id 1 and **must not** be mistaken for a
retransmission from the previous process; retransmitting `(session, id)` within one
session remains idempotent. The receiver echoes the session id on every acknowledgment, and
the client discards an ack stamped with a session other than its own.

### Python → game

```json
{"kind":"action","version":6,"client_session_id":"9f2c...","instance_id":"hollow_knight_0","request_id":42,
 "action":[0,0,0,0,0,0,1,0,0],"buttons":["attack"],"inputs":["attack"],"client_ts":123.4}
```

`action` is the raw length-9 binary vector; `buttons`/`inputs` are its derived token and
game-side-input names, carried for legibility. `buttons` is the authority — a receiver
that ignores `action` and applies `inputs` still behaves correctly. An all-zero vector
(`"action":[0,0,0,0,0,0,0,0,0]`) releases everything, and so does any vector with bit 8
set.

```json
{"kind":"cancel","version":6,"client_session_id":"9f2c...","instance_id":"hollow_knight_0","request_id":42,
 "reason":"episode_end","client_ts":124.0}
```

```json
{"kind":"release","version":6,"client_session_id":"9f2c...","instance_id":"hollow_knight_0","reason":"shutdown","client_ts":124.5}
```

```json
{"kind":"reset","version":6,"client_session_id":"9f2c...","instance_id":"hollow_knight_0","request_id":45,
 "scene":"GG_Radiance","level":0,"timeout_ms":20000,"client_ts":125.5}
```

```json
{"kind":"ping","version":6,"client_session_id":"9f2c...","instance_id":"hollow_knight_0","request_id":43,"client_ts":125.0}
```

### game → Python

```json
{"kind":"ack","version":6,"client_session_id":"9f2c...","instance_id":"hollow_knight_0","request_id":42,
 "status":"accepted","detail":"","server_ts":9.31,"frame_id":43897}
```

```json
{"kind":"ack","version":6,"client_session_id":"9f2c...","instance_id":"hollow_knight_0","request_id":45,
 "status":"progress","detail":"abandoning","server_ts":9.31,"frame_id":43902}
```

```json
{"kind":"error","version":6,"instance_id":"hollow_knight_0","request_id":42,
 "code":"unsafe_state","detail":"player is in a cutscene","server_ts":9.31}
```

`status` is one of `received`, `accepted`, `progress`, `rejected`, `completed`,
`cancelled`, `error`. `frame_id` is optional and, when present, is the game's own frame
counter at the moment the ack was produced.

**Validation.** Every inbound message is validated by `decode_message`: JSON object, known
`kind`, supported `version`, non-empty `instance_id` and `client_session_id`, integer
`request_id >= 1`, a length-9 binary `action` vector, a non-empty `scene` for a reset,
string lists, known `status`. Anything else raises `ProtocolError` and is discarded — a
malformed or foreign message can never be mis-applied as a command.

### The six lifecycle stages

```
created → transmitted → received → accepted → executed → observed
```

plus the off-chain terminals `rejected`, `failed`, `timed_out`, `cancelled`.

`observed` is the environment's own conclusion: it is set only after a **strictly newer**
observation has been read (`mark_observed`), never because a message was sent. The main
chain is monotonic — a late `received` after `accepted` cannot move the handle backwards.

`transmitted` means only that bytes left the client. It is never reported as `executed`.

`progress` maps to the `accepted` stage. It is a refinement of "the command was accepted",
never a claim that anything ran, and it is only ever sent for a `reset` — see below.

---

## 2b. The `reset` command

Every other message is instantaneous: `action` sets a button state, `cancel` and `release`
clear one. A `reset` is not. It **starts a named boss fight** and, when the game is already
on its way back, ends the one in progress. Its ack chain reflects which road it took:

```
received → accepted → progress(releasing) → progress(entering) → completed("fight_live")
```

The direct road — the normal one. The arena is loaded from wherever the knight is, including
a reload of the arena it is already standing in, because the game's own `Dream Entry` FSM
does the arrival (masks, control, GG transition). There is no detour through `GG_Workshop`.

```
received → accepted → progress(releasing) → progress(abandoning)
         → progress(workshop_ready) → progress(entering) → completed("fight_live")
```

The return road, used only when the receiver cannot take the direct one: the statue data has
not been read yet (it lives in `GG_Workshop`), or the game is already returning (a death or
boss defeat) and its own return must finish before a new load.

* `received` and `accepted` behave exactly as for an action.
* Each `progress` ack names the phase just entered, in `detail`. The names are protocol
  constants (`RESET_PHASES` in `protocol.py`, `ResetPhases` in the receiver's
  `Protocol.cs`; a contract test pins the two lists together). A failure therefore says
  **where** it stopped. Phases may be skipped — the direct road never reports `abandoning`
  or `workshop_ready` — and repeating a phase is allowed.
* `completed` carries `detail = "fight_live"` (`RESET_FIGHT_LIVE`): the new fight is
  genuinely live, not merely requested. Its `frame_id` is the game's frame counter at that
  moment.
* `rejected` carries a failure code naming the reason — `unknown_boss_scene:<name>`,
  `scene_not_loadable:<name>`, `not_in_GG_Workshop`, `hero_not_ready`,
  `fight_never_started`, `reset_in_progress` — plus `reset_unsupported` when no game-side
  handler is installed.

Two properties the environment depends on:

1. **Nothing is injected while it runs.** An `action` arriving mid-reset is answered
   `rejected` with `reset_in_progress`, and a second `reset` likewise. A button injected
   into a half-loaded scene would either be lost or move the knight under the transition.
2. **It cannot wedge the receiver.** A handler that throws, or a sequence that times out,
   ends in `rejected` and clears the engine's busy flag, so actions flow again.

`scene` is a Hollow Knight **scene name** (`GG_Radiance`), never a display name: the game
side resolves it against the statues it finds in `GG_Workshop`, so the vocabulary belongs
to the game rather than to this protocol. `scripts/list_bosses.py` prints the valid names
from the catalogue the receiver writes. `level` selects the Hall of Gods attunement tier
(0/1/2) and becomes the fight's `BossLevel`. `timeout_ms` is the receiver's own budget for
the whole sequence; the client keeps its own, shorter timeout so a stuck sequence comes
back as a named failure rather than a silent client-side timeout.

---

## 3. Client guarantees

`GameActionClient` is responsible for:

| guarantee | mechanism |
|---|---|
| unique request ids | a monotonic per-client counter; caller-supplied ids push the counter forward so generated ids can never collide |
| duplicate-command protection | re-sending a tracked `request_id` returns the existing handle and transmits nothing |
| no cross-instance routing | an ack whose `instance_id` differs from the client's is counted as `foreign_acks` and dropped |
| bounded waits | every wait is measured against an injected clock; nothing blocks indefinitely |
| retries | `TransportError` on send is retried up to `max_retries` with backoff; exhausted retries mark the command `failed` |
| timeouts | no ack within `ack_timeout_s` sets `timed_out` once and is counted |
| cancellation | `cancel(request_id)` sends a `cancel` and releases buttons; refused once the command has executed |
| safe release | `release_all()` on episode end and on `close()` |
| resets, not just actions | `send_reset(scene, level, timeout_ms)` shares the id/dedup/retry machinery; `wait_for_reset(request_id, timeout)` returns `(ok, detail)` and is `True` only on `executed`/`observed`, never on a timeout |

`client.diagnostics()` exposes the full counter set (`commands_created`,
`commands_transmitted`, `acks_received`, `commands_executed`, `command_timeouts`,
`retries`, `send_failures`, `duplicate_commands`, `foreign_acks`, `unmatched_acks`,
`resets`, `commands_progress`, …).

---

## 4. Transports

| transport | status |
|---|---|
| `MockTransport` | **implemented, unit-tested.** Fully in-memory and programmable: ack plans, dropped acks, failing sends, latency, foreign-instance acks. Used by every automated test and by mock mode. |
| `NullTransport` | **implemented, unit-tested.** Accepts and discards. Used by live mode with `action_transport: null` when real state should be read but nothing sent. Explicit, never a fallback. |
| `SocketTransport` | **implemented, unit-tested against a local Python stand-in server, and verified live** against Hollow Knight. Newline-delimited JSON over a local TCP socket, `host:port`, connect fails fast. This is the real transport. |
| `NamedPipeTransport` | **stub.** Raises `NotImplementedError` with a message saying why. |

`build_transport` rejects an unknown transport name outright. The environment never
substitutes a working-looking transport for a missing one.

---

## 5. Game-side integration

The game-side receiver now exists: [HKRLReceiver](https://github.com/ymy676/HKRLReceiver), a
standalone C# plugin. It is not part of this Python package and does not modify either
read-only reference project.

What it does (all as specified above):

* opens a **per-instance** TCP endpoint (the `action_endpoint` in the instance config) and
  reads newline-delimited JSON;
* validates `version`, `kind`, `instance_id`, `request_id` and the `action` vector exactly
  as this module does — the C# decoder is pinned against this module's own encoder by a
  contract test;
* discards commands stamped with another `instance_id`, so instances stay isolated;
* is idempotent per `(client_session_id, request_id)`: a retransmission is
  re-acknowledged, never re-applied, while a new client session may reuse request
  id 1 without inheriting the previous session's result;
* emits `received` → `accepted` → `completed` (and `rejected`/`cancelled`/`error`) with the
  same `request_id`/`instance_id`, carrying the game's `frame_id` when available;
* handles `cancel` (release that request's buttons) and `release` (release everything);
* applies the buttons through the game's **own** input layer — a MonoMod hook on
  `InputHandler.Update` overlays them onto `InputHandler.inputActions`, the same actions the
  hero reads, and recomputes `moveVector` through the game's own update method — and stops
  injecting and releases unless the game is in gameplay (`gameState == PLAYING`, not paused,
  a live hero, and the game's own `acceptingInput`). That last gate matters because the UI
  input module binds the same `inputActions`: `acceptingInput` is true in menus, so an
  overlay written there would navigate them;
* handles `reset` through the game's own scene machinery: ending a fight is
  `BossSceneController.DoDreamReturn()` (the pause-menu Exit / death path), and starting one
  mirrors `BossChallengeUI.LoadBoss` — including setting `BossSceneController.SetupEvent`,
  which is what makes the arena a standalone practice fight rather than a pantheon
  sequence. It reports each phase as a `progress` ack and completes only once the fight is
  live.

The reset sequence cannot run on the input hook: that hook lives on the knight, so it stops
firing for the whole of a scene transition — which is most of a reset. The plugin therefore
creates one `DontDestroyOnLoad` object (`ReceiverRunner`) that hosts the sequence's
coroutine, and that also drains the socket while the hero is absent. Whenever the hero
exists the hook stays authoritative, because `UnityInputSink` depends on being written
*after* InControl updates — an ordering only the hook can guarantee.

Status:

* **Protocol layer** (validation, isolation, de-duplication, lifecycle, cancel/release,
  reset admission and phase acks, errors, TCP/NDJSON framing): **implemented and tested
  offline**, including over a real loopback socket. It lives in the separate HKRLReceiver
  repository.
* **Input adapter** (MonoMod hook + InControl overlay): **implemented, verified live.** A
  first live run confirmed the protocol and jump/attack but exposed a movement defect — the
  hero walks off a vector InControl computes before the receiver's hook. The receiver now
  recomputes that vector through the game's own update method, and a live probe confirmed movement, jump and attack all move the knight. The
  gameplay gate — `gameState == PLAYING`, not paused, a live hero, `acceptingInput` — is
  implemented; `acceptingInput` alone is true in menus, which is how an instance changed
  the shared language setting, and the stricter gate awaits a live re-run.
* **Scene reset**: **implemented, verified live.** A normal reset reloads the requested
  arena in place (`releasing → entering`, about 0.25 s) with the boss back at full HP; the
  return road (`releasing → abandoning → workshop_ready → entering`) covers a cold statue
  cache and a game already returning from a death. The arena's entry gate name
  (`door_dreamEnter`) is the one detail that comes from scene data rather than from code,
  and the `entering` phase logs every `TransitionPoint` in the arena if it ever moves.

Live mode is therefore **verified**, and still fails fast rather than degrading:
`LiveIntegrationUnavailable` when configuration is missing, `TransportError` when the
endpoint refuses the connection, never a fallback to mock state or simulated input.

---

## 6. The episode boundary: `reset()`

Releasing the held keys is not an episode boundary. `reset()` sends a `reset` command
whenever `reset.enabled` is set, so an episode starts with the *first frame of a fight*
rather than with whatever the game was already doing.

```yaml
reset:
  enabled: true
  boss_scene: GG_Radiance   # a scene name; scripts/list_bosses.py prints the valid ones
  level: 0                  # Hall of Gods attunement tier
  first_reset: attach       # attach | restart
  on_failure: raise         # raise | warn
```

Four things are worth stating plainly:

* **Off by default.** Mock and replay have no game to restart, and a live run that only
  wants to observe should not start fights. Modes are never switched implicitly here either.
* **`first_reset: attach`** mirrors the reference project's `first_run` flag: the first
  `reset()` of a run only releases the keys and adopts whatever the game is already doing —
  the only sane thing when the game may already be sitting in a fight. Every later reset
  restarts.
* **A failed restart is an error, not a shrug.** With `on_failure: raise` (the default),
  `reset()` raises `ResetFailed`, whose message names the scene, the failure code the
  receiver gave and the phases reached. `warn` logs it and continues.
* **The first observation is proven to be from the new fight.** The reset's `completed` ack
  carries the game's `Time.frameCount`, which is the same quantity the producer writes as
  `frame_id`, so the environment waits for a frame with a strictly greater `frame_id`. That
  needs no `scene` field in the producer — which it does not emit — and it stops frames
  buffered from the old fight being handed back as the new episode. If no newer frame
  arrives in time, the environment attaches to the newest frame it saw and says so in
  `info['fight_reset']['observation_barrier'] == 'missed'`, rather than silently pretending.

`info['fight_reset']` reports the whole thing: `scene`, `level`, `request_id`, `ok`,
`reason`, the `phases` reached, the readiness `frame_id` and the barrier verdict. On a
`step()` it is `None`.

Manual checks:

```
python -m hk_rl_env.cli reset --config configs/live_example.yaml --scene GG_Radiance
python -m hk_rl_env.cli reset --boss absolute_radiance   # uses that folder's reset.boss_scene
```

`--boss` and `--config` are mutually exclusive; see
[`boss_configs.md`](boss_configs.md) for the per-boss folder layout and for why a boss's
producer name and its scene name are different names.

**What this does not do.** Episode *termination* is still not real: nothing tells the
environment a fight ended, so `terminated` remains the opt-in derived boss-defeat rule or
an explicit producer signal. The receiver already knows the scene, so reporting fight end
over this same channel is the natural next step — but it is a separate change.
