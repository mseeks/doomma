"""Shared fakes and fixtures for the test suite.

The agent's services depend on `Protocol` ports, so the whole decide/loop path
can be exercised against these in-memory fakes — no Ollama, no VizDoom, no
sockets. Keeping them in one place keeps the tests consistent.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

import pytest

from doomma.action import Action
from doomma.config import (
    AgentConfig,
    MemoryConfig,
    SamplingPolicy,
    TelemetryConfig,
    VisionConfig,
)
from doomma.decision import Decision
from doomma.observation import GameState
from doomma.perception import Frame, Hud, Pose
from doomma.ports import ModelRequest, ModelResponse


@dataclass
class FakeVisionModel:
    """A `VisionModel` that returns canned responses and records its requests."""

    responses: deque[ModelResponse]
    requests: list[ModelRequest] = field(default_factory=list)

    @classmethod
    def replying(cls, *texts: str, thinking: str = "") -> FakeVisionModel:
        """Build a model that returns one response per given text, in order."""
        return cls(
            deque(
                ModelResponse(
                    text=text,
                    thinking=thinking,
                    latency_ms=12.0,
                    input_tokens=100,
                    output_tokens=7,
                )
                for text in texts
            )
        )

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return self.responses.popleft()

    async def warm_up(self, model: str) -> None: ...

    async def close(self) -> None: ...


class StopLoopError(Exception):
    """Raised by `FakeEnvironment` to break the otherwise-infinite game loop."""


@dataclass
class FakeEnvironment:
    """An `Environment` that replays a scripted sequence of observations.

    ``reset`` returns successive ``resets``; ``step`` returns successive
    ``steps`` and raises `StopLoopError` once the script is exhausted, so a test can
    let `GameLoop.run` execute a bounded number of ticks.
    """

    resets: deque[GameState]
    steps: deque[GameState]
    actions: list[Action] = field(default_factory=list)

    async def ping(self) -> bool:
        return True

    async def reset(self) -> GameState:
        return self.resets.popleft()

    async def get_state(self) -> GameState:
        return self.steps[0]

    async def step(self, action: Action, tics: int) -> GameState:
        self.actions.append(action)
        if not self.steps:
            raise StopLoopError
        return self.steps.popleft()

    async def close(self) -> None: ...


@dataclass
class RecordingTelemetry:
    """A `TelemetrySink` that records every published message."""

    statuses: list[str] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    states: list[GameState] = field(default_factory=list)
    frames: list[Frame] = field(default_factory=list)

    async def start(self) -> None: ...

    def publish_status(self, message: str) -> None:
        self.statuses.append(message)

    def publish_decision(self, decision: Decision, *, raw_max: int) -> None:
        self.decisions.append(decision)

    def publish_game_state(self, state: GameState) -> None:
        self.states.append(state)

    def publish_frame(self, frame: Frame) -> None:
        self.frames.append(frame)

    async def close(self) -> None: ...


def make_state(
    *,
    frame: bytes | None = b"jpeg",
    variables: dict[str, float] | None = None,
    tic: int = 0,
    total_reward: float = 0.0,
    terminal: bool = False,
) -> GameState:
    """Build a `GameState` with sensible defaults for tests."""
    return GameState(
        frame=Frame(frame) if frame is not None else None,
        variables=variables or {},
        tic=tic,
        total_reward=total_reward,
        terminal=terminal,
    )


@pytest.fixture
def sample_config() -> AgentConfig:
    """A representative `AgentConfig` mirroring the shipped config.yaml shape."""
    return AgentConfig(
        sampling=SamplingPolicy(temperature=0.3, num_predict=64, think=True),
        vision=VisionConfig(frames=3),
        memory=MemoryConfig(recent_actions=8),
        telemetry=TelemetryConfig(raw_output_max_bytes=512, jsonl_path=None),
        image_tokens=256,
        tic_skip=3,
        fallback_action=Action.NOOP,
    )


@pytest.fixture
def hud() -> Hud:
    """A sample HUD."""
    return Hud(
        health=80,
        armor=10,
        weapon=2,
        ammo=30,
        pose=Pose(x=1.0, y=2.0, z=3.0, angle_deg=90.0),
        tic=5,
        total_reward=1.5,
    )


@pytest.fixture
def frames() -> tuple[Frame, ...]:
    """A two-frame sequence (oldest→newest)."""
    return (Frame(b"frame-0"), Frame(b"frame-1"))


def frame_sequence(*payloads: bytes) -> tuple[Frame, ...]:
    """Build a frame tuple from raw byte payloads."""
    return tuple(Frame(p) for p in payloads)


def states_from(payloads: Iterable[GameState]) -> deque[GameState]:
    """Convenience for building a deque of scripted states."""
    return deque(payloads)
