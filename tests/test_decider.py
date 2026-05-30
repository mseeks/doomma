from __future__ import annotations

import pytest

from conftest import FakeVisionModel
from doomma.action import Action
from doomma.config import AgentConfig
from doomma.decider import Decider
from doomma.decision import PARSE_FAILURE_NOTE, DecisionContext
from doomma.perception import Frame, Hud

pytestmark = pytest.mark.asyncio


def _context(hud: Hud, *, frames: int = 2, memory: str = "") -> DecisionContext:
    return DecisionContext(
        frames=tuple(Frame(f"f{i}".encode()) for i in range(frames)),
        hud=hud,
        memory=memory,
    )


async def test_returns_the_parsed_action(sample_config: AgentConfig, hud: Hud) -> None:
    model = FakeVisionModel.replying(
        "enemy on the left → TURN_LEFT", thinking="reasoning"
    )
    decider = Decider(
        model=model, model_tag="gemma", system_prompt="SYS", config=sample_config
    )

    decision = await decider.decide(_context(hud))

    assert decision.action is Action.TURN_LEFT
    assert decision.note == ""
    assert decision.thinking == "reasoning"
    assert (decision.latency_ms, decision.input_tokens, decision.output_tokens) == (
        12.0,
        100,
        7,
    )


async def test_falls_back_when_output_unparseable(
    sample_config: AgentConfig, hud: Hud
) -> None:
    model = FakeVisionModel.replying("the sky is blue")
    decider = Decider(
        model=model, model_tag="m", system_prompt="S", config=sample_config
    )

    decision = await decider.decide(_context(hud))

    assert decision.action is sample_config.fallback_action
    assert decision.note == PARSE_FAILURE_NOTE
    # The unparseable text is still surfaced for debugging.
    assert decision.raw_output == "the sky is blue"


async def test_builds_a_request_from_context_and_config(
    sample_config: AgentConfig, hud: Hud
) -> None:
    model = FakeVisionModel.replying("FORWARD")
    decider = Decider(
        model=model, model_tag="gemma:tag", system_prompt="SYS", config=sample_config
    )

    ctx = _context(hud, frames=2, memory="FORWARD → SHOOT")
    await decider.decide(ctx)

    request = model.requests[0]
    assert request.model == "gemma:tag"
    assert request.system == "SYS"
    assert request.frames == ctx.frames
    assert request.sampling is sample_config.sampling
    assert request.prompt == ctx.to_prompt()


async def test_context_window_scales_with_frame_count(
    sample_config: AgentConfig, hud: Hud
) -> None:
    model = FakeVisionModel.replying("FORWARD", "FORWARD")
    decider = Decider(
        model=model, model_tag="m", system_prompt="S", config=sample_config
    )

    await decider.decide(_context(hud, frames=2))
    # image_tokens(256) * frames(2) + num_predict(64) + headroom(1024) = 1600,
    # but the floor of 2048 wins here.
    assert model.requests[0].num_ctx == 2048

    await decider.decide(_context(hud, frames=8))
    # 256 * 8 + 64 + 1024 = 3136, above the floor.
    assert model.requests[1].num_ctx == 256 * 8 + 64 + 1024


async def test_empty_frame_sequence_still_sizes_for_one_view(
    sample_config: AgentConfig, hud: Hud
) -> None:
    model = FakeVisionModel.replying("FORWARD")
    decider = Decider(
        model=model, model_tag="m", system_prompt="S", config=sample_config
    )

    await decider.decide(DecisionContext(frames=(), hud=hud))

    assert model.requests[0].num_ctx == 2048  # max(2048, 256*1 + 64 + 1024)
