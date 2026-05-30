# CLAUDE.md

Guide for AI (and human) engineers working in this codebase. It covers how the
code is organized and the conventions to keep. For *runtime behavior and
operational rationale* read [AGENTS.md](AGENTS.md); for *usage* read
[README.md](README.md).

## What this is

`doomma` is a local vision-language agent that plays DOOM. One Gemma model, one
call per tick, sees a short sequence of frames and chooses one action. There is
no tiered model stack, no heuristic policy, and no deterministic guard over the
model's choice (see AGENTS.md §2.3). Do not reintroduce one.

## The three services

Each is its own container with its own pinned `requirements.txt`:

| Service     | Directory     | Role                                                       |
| ----------- | ------------- | ---------------------------------------------------------- |
| `agent`     | `agent/`      | The brain, the `doomma` package. Where the logic lives.    |
| `vizdoom`   | `doom_env/`   | The VizDoom ZMQ server (the world the agent acts on).      |
| `dashboard` | `dashboard/`  | FastAPI fan-out: MJPEG frames + WebSocket telemetry.       |

> The Compose **service** is named `vizdoom` (the network host the agent dials);
> its **directory** is `doom_env/` so it doesn't shadow the `vizdoom` pip
> package on the Python path.

## The `doomma` package (agent/doomma)

Layered so the dependency arrows only ever point inward. Adapters depend on
ports and the domain; the domain depends on nothing but the standard library.

```
domain      action · perception · observation · decision · config
              └ immutable value objects + pure functions; no I/O
ports       ports.py
              └ Protocols the services depend on (VisionModel, Environment, TelemetrySink)
services    decider · loop
              └ orchestration written in domain terms
adapters    ollama · environment · telemetry
              └ the I/O edges that implement the ports
composition __main__ · settings
              └ reads config, wires the adapters, runs the loop
```

The payoff of the ports: `Decider` and `GameLoop` are exercised in tests against
in-memory fakes (`tests/conftest.py`), with no Ollama, no VizDoom, no sockets.

## Ubiquitous language

These names mean exactly one thing across the codebase. Reuse them; don't invent
synonyms.

| Term              | Meaning                                                                 |
| ----------------- | ---------------------------------------------------------------------- |
| `Action`          | A discrete move (`StrEnum`). The single source of truth for the action set. |
| `Frame`           | One JPEG-encoded game frame (`NewType` over `bytes`).                   |
| `Hud`             | The status-bar numbers (health/armor/weapon/ammo) plus telemetry pose. |
| `GameState`       | One parsed observation from the environment.                           |
| `DecisionContext` | Everything the model is shown for one tick (frames + HUD + memory).    |
| `Decision`        | What the model returned for one tick (action + latency/tokens/reasoning). |
| `AgentConfig`     | The typed gameplay config, parsed once from `config.yaml`.             |
| `Settings`        | The typed deployment config, read once from environment variables.     |

## Conventions

These are not negotiable style preferences; they are what keeps logic in the
type system and the code reading like a small DSL.

1. **Make illegal states unrepresentable.** Trade in `Action`, not `str`; in
   `GameState`, not `dict`. The old runtime "is this a valid action?" check is
   gone because the types now guarantee it.
2. **Parse, don't validate.** Untyped wire data (Ollama JSON, VizDoom msgpack,
   YAML, env vars) crosses into the domain in exactly one place each:
   `GameState.from_reply`, `parse_generate_response`, `AgentConfig.from_mapping`,
   `Settings.from_env`. Everything downstream is typed.
3. **Immutable value objects.** Domain types are `@dataclass(frozen=True,
   slots=True)`. Behavior that belongs to a value lives on it (`Action.parse`,
   `DecisionContext.to_prompt`, `Decision.to_record`).
4. **Pure core, effects at the edges.** Logic is pure functions; only the
   adapters and the composition root touch the network, sockets, or files. When
   an adapter has interesting logic, factor the pure part out (e.g.
   `build_generate_payload`) so it can be tested without I/O.
5. **Depend on ports, not clients.** Services take a `Protocol`, never a concrete
   adapter.
6. **Comments explain *why*.** The code shows *how*. Only comment what is
   intricate, nuanced, or non-obvious; the existence of a "why" is the filter.
7. **Strict typing on the services.** `agent/doomma`, `doom_env`, and
   `dashboard` pass `mypy --strict`. The host-side capture scripts are
   ruff-linted/formatted but not strictly typed (they are Playwright/ffmpeg
   glue).

## The action-space contract (invariant)

`doomma.action.Action` (agent) and `doom_env/actions.py` `ACTION_NAMES` (server)
must describe the same action set. They live in different containers and can't
import each other at runtime, so `tests/test_env_actions.py` asserts the sets are
equal. If you add or rename an action, change both sides; the test will fail
until you do.

## Running the checks

```bash
.venv/bin/ruff format .     # format (Google style)
.venv/bin/ruff check .      # lint
.venv/bin/mypy              # type-check the three services
.venv/bin/pytest            # the suite (fast; no Docker/model needed)
```

See [README.md](README.md#development) for first-time environment setup. The
suite runs in well under a second; run it after any change.

## Where to change what

| To change…                          | Edit                                                            |
| ----------------------------------- | -------------------------------------------------------------- |
| The action set                      | `agent/doomma/action.py` **and** `doom_env/actions.py`         |
| What the model is told              | `agent/prompts/agent.txt`                                      |
| Sampling / vision / memory tunables | `agent/config.yaml` (typed by `agent/doomma/config.py`)        |
| The decision pipeline               | `agent/doomma/decider.py`, `agent/doomma/loop.py`              |
| The Ollama HTTP shape               | `agent/doomma/ollama.py`                                       |
| HUD fields the model sees           | `agent/doomma/perception.py` (`Hud.to_prompt_dict`)           |
| The dashboard UI                    | `dashboard/static/index.html`                                 |

## Things not to do

- Don't reintroduce a deterministic action policy or heuristic guard (AGENTS.md §2.3).
- Don't pass untyped dicts around; parse to a value object at the boundary.
- Don't run Ollama in a container on macOS (AGENTS.md §2.1).
- Don't let the action sets in `action.py` and `doom_env/actions.py` drift.
