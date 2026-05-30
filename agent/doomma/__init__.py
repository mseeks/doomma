"""doomma — a local vision-language model that plays DOOM, one frame at a time.

The package is layered so the dependency arrows only ever point inward:

* **domain** (`action`, `perception`, `observation`, `decision`, `config`) —
  immutable value objects and pure functions; no I/O, no third-party clients.
* **ports** (`ports`) — `Protocol`s the domain services depend on.
* **services** (`decider`, `loop`) — orchestration expressed in domain terms.
* **adapters** (`ollama`, `environment`, `telemetry`) — the I/O edges that
  implement the ports.
* **composition** (`__main__`, `settings`) — wiring it all together.

Only the dependency-free domain types are re-exported here, so ``import
doomma`` never drags in httpx or pyzmq. Import adapters from their own modules.
"""

from __future__ import annotations

from doomma.action import Action
from doomma.config import (
    AgentConfig,
    MemoryConfig,
    SamplingPolicy,
    TelemetryConfig,
    VisionConfig,
)
from doomma.decision import Decision, DecisionContext
from doomma.observation import GameState
from doomma.perception import Frame, Hud, Pose

__all__ = [
    "Action",
    "AgentConfig",
    "Decision",
    "DecisionContext",
    "Frame",
    "GameState",
    "Hud",
    "MemoryConfig",
    "Pose",
    "SamplingPolicy",
    "TelemetryConfig",
    "VisionConfig",
]
