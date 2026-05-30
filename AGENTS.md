# AGENTS.md

How this project actually behaves, and why. This is the operational source of
truth. For the **code architecture and conventions** read
[CLAUDE.md](CLAUDE.md); for **usage** read [README.md](README.md).

---

## 1. What this is

`doomma` is a local, multimodal AI agent that plays DOOM. It is a **testbed for
letting a single vision-language model drive real-time-ish behaviour directly
from pixels**. Gemma looks at a short sequence of game frames and picks the next
action, every tick.

Three containers + Ollama on the host:

```
browser ──► dashboard ◄── agent ──► vizdoom (doom_env)
                            │
                            └─► host.docker.internal:11434 (Ollama on host)
```

- **doom_env** ([doom_env/](doom_env)) runs VizDoom headless in synchronous
  `PLAYER` mode and exposes a ZMQ REQ/REP server. Frames are JPEG-encoded; the
  reply also carries HUD game variables. (Labels/depth/automap buffers are off,
  so the agent reads the scene from the frame alone.) The Compose service is named
  `vizdoom`; the directory is `doom_env/` so it doesn't shadow the `vizdoom` pip
  package on the Python path.
- **agent** ([agent/](agent)) is the brain, the `doomma` package. Pure async
  Python. Polls the environment, builds a tiny context (recent frames + HUD +
  recent-action trail), makes **one** Gemma call, steps the game, ships
  telemetry.
- **dashboard** ([dashboard/](dashboard)) is the FastAPI hub. The agent sends JSON
  telemetry + JPEG frames over an internal WebSocket; browsers receive telemetry
  over WebSocket and frames over MJPEG.
- **Ollama** runs **natively on the host** (Metal-accelerated). Containers
  reach it via `host.docker.internal:11434`.

---

## 2. Why these specific choices

When something breaks, check whether you're violating one of these before
patching symptoms.

### 2.1 Ollama runs on the host, never in a container

Docker Desktop and Colima both run containers in a Linux VM that **cannot access
Apple's Metal GPU**. Running Ollama inside the VM falls back to CPU and is
10–20× slower. Even on Linux with NVIDIA, keeping Ollama on the host keeps the
architecture portable.

### 2.2 Synchronous `PLAYER` mode, not `ASYNC_PLAYER`

The agent runs at single-digit Hz; VizDoom's tick is 35 Hz. In `ASYNC_PLAYER`
the game advances regardless of whether the agent responded, which is
nondeterministic and hard to debug. We use `PLAYER` mode and advance with
`make_action(vec, tics=N)` where `N` is `tic_skip`. The agent dictates the clock.

### 2.3 The model decides; we don't second-guess it

There is **no** heuristic policy, action sanitizer, combat-combine, anti-stall
guard, or stuck-escape state machine. Whatever the model returns that parses to a
valid action is what the game executes. The only fallback is when the output
can't be parsed at all → `fallback_action` (NOOP), recorded with note
`parse-fail`.

This is the whole point of the current design. If play quality is poor, the
levers are the **prompt**, the **model tag**, the **image-token budget**, and
**reasoning**, not new deterministic rules. If you find yourself adding
`if state.x: action = Y`, stop; that's the thing this rewrite removed on purpose.

### 2.4 Perception is just the HUD

[agent/doomma/perception.py](agent/doomma/perception.py) extracts only HUD
numbers (health, armor, weapon, ammo): the figures a human reads off the status
bar that aren't legible in a 320×240 JPEG. Everything spatial is left to the
model's vision. Position/angle/tic are parsed for telemetry and as a hook for
future spatial memory, but are **not** sent to the model as guidance.

### 2.5 Reasoning is ON (`sampling.think: true`)

Small models can *see* an off-center enemy but, one-shot, can't reliably turn
that into the right `TURN_*` token. They default to `SHOOT` (and miss) or
`FORWARD`. Letting the model reason first fixes it: it writes a short trace
("monster on the left → turn toward it") and emits the correct turn.

Cost & gotcha: the reasoning trace and the final action word **share** the
`num_predict` budget. If the trace overruns it, `response` comes back empty →
`parse-fail` → NOOP stall. Mitigations, both in place: `num_predict` is large,
and the prompt tells the model to reason *briefly* and end with one action word.
If you see `parse-fail` flooding, raise `num_predict`. The context window
(`num_ctx`) is sized in [decider.py](agent/doomma/decider.py) to hold every
frame plus the system prompt plus the full trace, so long traces aren't
truncated mid-thought.

### 2.6 `keep_alive: -1` on every Ollama call

Default `keep_alive` is 5 minutes; without `-1`, Ollama unloads + reloads the
model between calls and pays a multi-second reload each time. See `KEEP_ALIVE`
in [agent/doomma/ollama.py](agent/doomma/ollama.py).

### 2.7 Telemetry coalesces frames

The agent produces frames faster than the dashboard can render them.
[agent/doomma/telemetry.py](agent/doomma/telemetry.py) always sends the
**latest** frame (older frames dropped), but every decision/state/status message
is queued and sent in order.

### 2.8 Public registries

The Dockerfiles build against **public** registries (`python:3.11-slim-bookworm`
from Docker Hub and the default PyPI index), so the stack builds anywhere. On a
TLS-intercepting corporate network you'd need to re-add a CA bundle + index
mirror to the three Dockerfiles.

---

## 3. The decision pipeline (one tick)

```
environment.get_state / step  ──►  GameState
        │
        ▼
roll the newest frame into the vision buffer (oldest→newest)
        │
        ▼
DecisionContext(frames, Hud.from_variables(...), recent-action trail)
        │
        ▼
Decider.decide(ctx)        [ONE Gemma call → one action]
        │                  (unparseable → fallback_action, note "parse-fail")
        ▼
environment.step(action, tic_skip)
        │
        ▼
publish telemetry (decision + state + frame)
```

That's the whole thing; see [agent/doomma/loop.py](agent/doomma/loop.py). No
tiers, no escalation, no guards.

---

## 4. Memory

Two cheap signals, both in the prompt/context layer:

1. **Multi-frame vision.** A short rolling buffer of recent frames
   (`vision.frames`), passed oldest→newest, so the model perceives motion from
   the pixels.
2. **Recent-action trail.** The last N actions (`memory.recent_actions`) as a
   human-readable string.

Grow memory in [decision.py](agent/doomma/decision.py) `DecisionContext`, not by
reintroducing a deterministic policy in its name.

---

## 5. Configuration (where to change what)

| Want to change…                        | Edit                                                                    |
| -------------------------------------- | ----------------------------------------------------------------------- |
| Which model the agent uses             | [.env](.env) (`MODEL`)                                                   |
| Which scenario VizDoom loads           | [.env](.env) (`SCENARIO`)                                                |
| Temperature / output-token budget      | [agent/config.yaml](agent/config.yaml) `sampling`                        |
| Whether the model reasons              | [agent/config.yaml](agent/config.yaml) `sampling.think`                  |
| Context size per frame (`num_ctx` input)| [agent/config.yaml](agent/config.yaml) `image_tokens`                    |
| Frames per decision                    | [agent/config.yaml](agent/config.yaml) `vision.frames`                   |
| Game tics per decision                 | [agent/config.yaml](agent/config.yaml) `tic_skip`                        |
| Recent actions remembered              | [agent/config.yaml](agent/config.yaml) `memory.recent_actions`          |
| What the model is told                 | [agent/prompts/agent.txt](agent/prompts/agent.txt)                      |
| The action set / button mapping        | [agent/doomma/action.py](agent/doomma/action.py) **and** [doom_env/actions.py](doom_env/actions.py) |
| HUD fields fed to the model            | [agent/doomma/perception.py](agent/doomma/perception.py) `Hud`          |
| Dashboard UI                           | [dashboard/static/index.html](dashboard/static/index.html)             |

`config.yaml` is parsed once at startup into a typed `AgentConfig`; apply changes
with `docker compose restart agent`.

---

## 6. Common workflows

### First-time setup

```bash
colima start --cpu 4 --memory 8 --disk 30
brew services stop ollama
OLLAMA_HOST=0.0.0.0:11434 nohup ollama serve > /tmp/ollama.log 2>&1 &
ollama pull gemma4:e4b               # or gemma3:12b / any multimodal tag
cp .env.example .env
docker compose up --build -d
open http://localhost:8080
```

### Iterating on the agent or prompt

```bash
docker compose build agent && docker compose up -d agent
```

The code is baked into the image; `config.yaml` and `prompts/` are also
bind-mounted, so config/prompt tweaks apply on `docker compose restart agent`
without a rebuild. `doom_env` and `dashboard` rarely change.

### Inspecting the decision log

```bash
docker compose exec -T agent tail -f /app/logs/decisions.jsonl
```

Each line is one decision: useful fields are `action`, `note` (`parse-fail`),
`latency_ms`, `input_tokens`, `output_tokens`, `raw_output`, `thinking`. The
`tier` field is always `"agent"` now; it's kept only so the dashboard and probes
have a stable field.

---

## 7. Known failure modes

| Symptom                                    | Cause                                                  | Fix                                                                  |
| ------------------------------------------ | ----------------------------------------------------- | ------------------------------------------------------------------- |
| All decisions are `NOOP parse-fail`        | Reasoning burned `num_predict` before the action word | Raise `sampling.num_predict` (or set `think: false`)                |
| Decisions are slow (1+ s gaps)             | Model unloaded between calls                           | Confirm `keep_alive: -1`; check `ollama ps` shows it resident       |
| Agent stands still / spins                 | The model is genuinely making poor choices            | Tune the **prompt**, try a **bigger model**, raise `sampling.num_predict`. Resist a guard. |
| Connection refused to Ollama               | Ollama on 127.0.0.1, not 0.0.0.0                       | `OLLAMA_HOST=0.0.0.0:11434 ollama serve`                            |
| Dashboard MJPEG stream blank               | Agent hasn't started pushing frames                   | Check `docker compose logs agent` for VizDoom connection errors     |
| `vizdoom` exits with `Could not find … wad`| Scenario name typo or custom WAD missing              | Use a bundled scenario ([doom_env/scenarios/README.md](doom_env/scenarios/README.md)) |
| Player barely moves (basic.cfg)            | `basic.cfg`'s map keeps the player near-stationary by design (movement isn't rewarded); buttons are NOT the constraint, since the server forces the full canonical set for every scenario | Switch to `deadly_corridor.cfg` or another movement scenario        |

---

## 8. Testing & validation

There is a real, fast test suite plus static checks. None need Docker, Ollama,
or VizDoom. The services depend on ports the tests fake.

```bash
.venv/bin/ruff check .      # lint (Google style)
.venv/bin/mypy              # strict type-check (agent, doom_env, dashboard)
.venv/bin/pytest            # unit + integration suite
```

For the **live** stack, the two probes observe a running system without
resetting it:

```bash
docker compose exec -T agent python -m doomma.probes.behavior --duration 60
docker compose exec -T agent python -m doomma.probes.dashboard --duration 10
```

The behaviour probe samples VizDoom state, tails the JSONL log, and exits
non-zero if the agent isn't moving, tics stall, decisions stop, parse-fails
flood, or the action stream collapses to SHOOT/NOOP. The dashboard probe checks
that `/stream.mjpg` and `/telemetry` are delivering.

---

## 9. Invariants you must not break

1. **The action set is defined twice and must agree.**
   [agent/doomma/action.py](agent/doomma/action.py) `Action` and
   [doom_env/actions.py](doom_env/actions.py) `ACTION_NAMES` describe the same
   set. They're in different containers and can't import each other, so
   `tests/test_env_actions.py` asserts equality, so add an action on both sides or
   that test fails. The canonical set is
   `NOOP FORWARD BACK TURN_LEFT TURN_RIGHT STRAFE_LEFT STRAFE_RIGHT SHOOT USE`.
2. **The Ollama HTTP shape must stay correct.** `images` is a list of base64
   strings in the JSON body. If a future Ollama release renames that field, fix
   `build_generate_payload` in [ollama.py](agent/doomma/ollama.py).
3. **`keep_alive` must be `-1`** (or a long duration).
4. **Synchronous PLAYER mode in VizDoom.** Don't switch to ASYNC_PLAYER without
   re-deriving the tic_skip story.
5. **The dashboard never receives frames over its public WebSocket.** Frames go
   through the MJPEG endpoint only.
6. **Don't reintroduce a deterministic action policy** (§2.3).

---

## 10. Out-of-scope / future

- **Richer memory** (§4): a model-authored running note or coarse map.
- **A background planner**: a slower, occasional high-level "intent" call
  feeding the per-tick decider. (The one place a second model could earn its
  keep.)
- Reading the HUD off the status bar with vision too, retiring the variable feed.

If you implement any of these, update §3 (pipeline), §4 (memory), and §5 (config)
so the next agent knows what's real.

---

## 11. Don't do these

- **Don't run Ollama in a container** on macOS (§2.1).
- **Don't set `OLLAMA_FLASH_ATTENTION=1`** on Apple Silicon; it hangs Gemma on
  prompts > ~500 tokens.
- **Don't add `OLLAMA_KV_CACHE_TYPE=q8_0`**, which is known to interact badly with Gemma
  vision.
- **Don't use `ASYNC_PLAYER` mode** for the long-running agent.
- **Don't write commercial Doom WAD files into this repo.** Freedoom ships with
  the `vizdoom` pip package.
- **Don't reintroduce heuristic action guards** to paper over weak model play
  (§2.3, §9.6). Fix the prompt/model/reasoning instead.
