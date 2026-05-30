"""Integration tests for the game loop, driven entirely by in-memory fakes."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import replace

import pytest

from conftest import (
    FakeEnvironment,
    FakeVisionModel,
    RecordingTelemetry,
    StopLoopError,
    make_state,
)
from doomma.action import Action
from doomma.config import AgentConfig, MemoryConfig, VisionConfig
from doomma.decider import Decider
from doomma.loop import GameLoop
from doomma.perception import Frame

pytestmark = pytest.mark.asyncio


def _loop(
    *,
    model: FakeVisionModel,
    environment: FakeEnvironment,
    telemetry: RecordingTelemetry,
    config: AgentConfig,
) -> GameLoop:
    decider = Decider(
        model=model, model_tag="gemma", system_prompt="SYS", config=config
    )
    return GameLoop(
        environment=environment,
        decider=decider,
        telemetry=telemetry,
        config=config,
    )


async def test_decides_and_steps_each_tick(sample_config: AgentConfig) -> None:
    environment = FakeEnvironment(
        resets=deque([make_state(frame=b"r0", tic=0)]),
        steps=deque([make_state(frame=b"s1", tic=3), make_state(frame=b"s2", tic=6)]),
    )
    model = FakeVisionModel.replying("FORWARD", "SHOOT", "BACK")
    telemetry = RecordingTelemetry()
    loop = _loop(
        model=model, environment=environment, telemetry=telemetry, config=sample_config
    )

    # The loop runs forever; the fake environment stops it once steps run out.
    with pytest.raises(StopLoopError):
        await loop.run()

    assert telemetry.statuses[0] == "resetting"
    assert environment.actions == [Action.FORWARD, Action.SHOOT, Action.BACK]
    assert [d.action for d in telemetry.decisions] == [
        Action.FORWARD,
        Action.SHOOT,
        Action.BACK,
    ]
    # One broadcast after the reset, then one after each completed step.
    assert telemetry.frames == [Frame(b"r0"), Frame(b"s1"), Frame(b"s2")]


async def test_vision_buffer_and_memory_grow_across_ticks(
    sample_config: AgentConfig,
) -> None:
    environment = FakeEnvironment(
        resets=deque([make_state(frame=b"r0")]),
        steps=deque([make_state(frame=b"s1")]),
    )
    model = FakeVisionModel.replying("FORWARD", "SHOOT")
    telemetry = RecordingTelemetry()
    loop = _loop(
        model=model, environment=environment, telemetry=telemetry, config=sample_config
    )

    with pytest.raises(StopLoopError):
        await loop.run()

    first, second = model.requests[0], model.requests[1]
    assert first.frames == (Frame(b"r0"),)
    assert second.frames == (Frame(b"r0"), Frame(b"s1"))
    # Memory carries the previous action into the next decision's prompt.
    assert "recent_actions" not in first.prompt
    assert "FORWARD" in second.prompt


async def test_episode_reset_clears_buffers(sample_config: AgentConfig) -> None:
    environment = FakeEnvironment(
        resets=deque([make_state(frame=b"r0"), make_state(frame=b"r1")]),
        steps=deque([make_state(frame=b"dead", terminal=True)]),
    )
    model = FakeVisionModel.replying("FORWARD", "SHOOT")
    telemetry = RecordingTelemetry()
    loop = _loop(
        model=model, environment=environment, telemetry=telemetry, config=sample_config
    )

    with pytest.raises(StopLoopError):
        await loop.run()

    assert "episode done; resetting" in telemetry.statuses
    # After the reset, the frame buffer and action memory start fresh: the second
    # decision sees only the post-reset frame and no recent-action trail.
    assert model.requests[1].frames == (Frame(b"r1"),)
    assert "recent_actions" not in model.requests[1].prompt
    # The death frame is broadcast for display but never reaches any decision —
    # the terminal `continue` skips the append, and reset clears the buffer.
    assert Frame(b"dead") in telemetry.frames
    assert all(Frame(b"dead") not in request.frames for request in model.requests)


async def test_handles_a_frameless_observation(sample_config: AgentConfig) -> None:
    # When the environment returns no frame, the loop still decides and steps;
    # the decision context simply carries an empty frame sequence.
    environment = FakeEnvironment(
        resets=deque([make_state(frame=None)]),
        steps=deque(),
    )
    model = FakeVisionModel.replying("FORWARD")
    telemetry = RecordingTelemetry()
    loop = _loop(
        model=model, environment=environment, telemetry=telemetry, config=sample_config
    )

    with pytest.raises(StopLoopError):
        await loop.run()

    assert model.requests[0].frames == ()
    assert environment.actions == [Action.FORWARD]
    assert telemetry.frames == []  # nothing to show when there's no frame


async def test_buffers_evict_oldest_and_preserve_order() -> None:
    # frames=2, recent_actions=2: after enough ticks, only the last two of each
    # survive, oldest evicted, in oldest->newest order.
    config = replace(
        # build from a minimal mapping so unrelated tunables stay realistic
        AgentConfig.from_mapping(
            {
                "sampling": {"temperature": 0.0, "num_predict": 16, "think": False},
                "image_tokens": 64,
                "telemetry": {"raw_output_max_bytes": 512},
            }
        ),
        vision=VisionConfig(frames=2),
        memory=MemoryConfig(recent_actions=2),
    )
    environment = FakeEnvironment(
        resets=deque([make_state(frame=b"r0")]),
        steps=deque(
            [make_state(frame=b"s1"), make_state(frame=b"s2"), make_state(frame=b"s3")]
        ),
    )
    model = FakeVisionModel.replying("FORWARD", "TURN_LEFT", "SHOOT", "BACK")
    telemetry = RecordingTelemetry()
    loop = _loop(
        model=model, environment=environment, telemetry=telemetry, config=config
    )

    with pytest.raises(StopLoopError):
        await loop.run()

    last = model.requests[-1]
    assert last.frames == (Frame(b"s2"), Frame(b"s3"))  # r0, s1 evicted
    assert json.loads(last.prompt)["recent_actions"] == "TURN_LEFT → SHOOT"
