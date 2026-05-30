"""The seams between the domain and the outside world.

The game loop and decider depend on these `Protocol`s, never on concrete
clients. That inversion is what lets the loop be exercised in tests against
in-memory fakes — no Ollama, no VizDoom, no sockets — while production wires in
the real adapters from ``doomma.ollama``, ``doomma.environment`` and
``doomma.telemetry``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from doomma.action import Action
from doomma.config import SamplingPolicy
from doomma.decision import Decision
from doomma.observation import GameState
from doomma.perception import Frame


@dataclass(frozen=True, slots=True)
class ModelRequest:
    """One fully-specified generation call to the vision-language model."""

    model: str
    system: str
    prompt: str
    frames: tuple[Frame, ...]
    sampling: SamplingPolicy
    # Context window sized to hold every frame, the system prompt, and the full
    # reasoning trace plus action word — see ``Decider`` for the derivation.
    num_ctx: int


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """The model's reply to a `ModelRequest`."""

    text: str
    thinking: str
    latency_ms: float
    input_tokens: int
    output_tokens: int


class VisionModel(Protocol):
    """A multimodal model that turns a request into a reply."""

    async def warm_up(self, model: str) -> None:
        """Load the weights and keep them resident, paying cold-start once."""
        ...

    async def generate(self, request: ModelRequest) -> ModelResponse:
        """Run one non-streaming generation."""
        ...

    async def close(self) -> None:
        """Release any held connections."""
        ...


class Environment(Protocol):
    """The Doom world the agent acts on."""

    async def ping(self) -> bool:
        """Return whether the environment is reachable."""
        ...

    async def reset(self) -> GameState:
        """Start a fresh episode and return its first observation."""
        ...

    async def get_state(self) -> GameState:
        """Return the current observation without advancing the game."""
        ...

    async def step(self, action: Action, tics: int) -> GameState:
        """Apply ``action`` for ``tics`` game tics and return the result."""
        ...

    async def close(self) -> None:
        """Release any held connections."""
        ...


class TelemetrySink(Protocol):
    """Where the agent narrates what it sees and decides."""

    async def start(self) -> None:
        """Begin delivering buffered telemetry."""
        ...

    def publish_status(self, message: str) -> None:
        """Emit a lifecycle/heartbeat note (resetting, warm, episode done)."""
        ...

    def publish_decision(self, decision: Decision, *, raw_max: int) -> None:
        """Emit a per-tick decision record."""
        ...

    def publish_game_state(self, state: GameState) -> None:
        """Emit the current tic / reward / HUD variables."""
        ...

    def publish_frame(self, frame: Frame) -> None:
        """Offer the latest frame (older frames may be dropped)."""
        ...

    async def close(self) -> None:
        """Flush and stop delivery."""
        ...
