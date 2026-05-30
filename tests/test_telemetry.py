from __future__ import annotations

import asyncio
import base64
import json

import pytest

from conftest import make_state
from doomma.action import Action
from doomma.decision import Decision
from doomma.perception import Frame
from doomma.telemetry import (
    _QUEUE_CAPACITY,
    Telemetry,
    _coerce_int,
    telemetry_ws_url,
)


def test_ws_url_conversion() -> None:
    assert telemetry_ws_url("http://dashboard:8080") == "ws://dashboard:8080/internal"
    assert telemetry_ws_url("https://host:1/") == "wss://host:1/internal"
    # A bare host (no scheme) still gets the /internal suffix.
    assert telemetry_ws_url("host:9") == "host:9/internal"


def test_coerce_int_drops_only_whole_numbers() -> None:
    whole = _coerce_int(5.0)
    assert whole == 5
    assert isinstance(whole, int)
    assert _coerce_int(5.5) == 5.5


@pytest.mark.asyncio
async def test_publish_game_state_enqueues_coerced_variables() -> None:
    telemetry = Telemetry("ws://x/internal", None)
    state = make_state(
        variables={"HEALTH": 80.0, "POSITION_X": 1.5}, tic=7, total_reward=2.0
    )

    telemetry.publish_game_state(state)

    msg = telemetry._queue.get_nowait()
    assert msg["type"] == "state"
    assert msg["tic"] == 7
    assert msg["total_reward"] == 2.0
    assert msg["variables"] == {"HEALTH": 80, "POSITION_X": 1.5}


@pytest.mark.asyncio
async def test_terminal_state_reports_null_tic() -> None:
    # The episode-ending observation has no live tic; it must be null, not 0.
    telemetry = Telemetry("ws://x/internal", None)
    telemetry.publish_game_state(make_state(terminal=True, tic=0, total_reward=5.0))
    msg = telemetry._queue.get_nowait()
    assert msg["tic"] is None
    assert msg["total_reward"] == 5.0


@pytest.mark.asyncio
async def test_publish_frame_keeps_only_the_latest() -> None:
    telemetry = Telemetry("ws://x/internal", None)
    telemetry.publish_frame(Frame(b"old"))
    telemetry.publish_frame(Frame(b"new"))
    assert telemetry._latest_frame is not None
    assert base64.b64decode(telemetry._latest_frame["jpeg_b64"]) == b"new"


@pytest.mark.asyncio
async def test_decisions_are_appended_to_the_jsonl_log(tmp_path) -> None:
    log = tmp_path / "decisions.jsonl"
    telemetry = Telemetry("ws://x/internal", str(log))
    decision = Decision(
        model="gemma",
        action=Action.FORWARD,
        latency_ms=12.0,
        input_tokens=100,
        output_tokens=7,
        raw_output="FORWARD",
    )
    telemetry.publish_decision(decision, raw_max=512)
    await telemetry.close()

    record = json.loads(log.read_text().strip())
    assert record["type"] == "decision"
    assert record["action"] == "FORWARD"
    assert record["tier"] == "agent"


@pytest.mark.asyncio
async def test_queue_overflow_drops_oldest() -> None:
    telemetry = Telemetry("ws://x/internal", None)
    for i in range(_QUEUE_CAPACITY + 10):
        telemetry.publish_status(f"s{i}")
    # The queue never exceeds capacity; the freshest messages survive.
    assert telemetry._queue.qsize() == _QUEUE_CAPACITY
    newest = telemetry._queue._queue[-1]  # type: ignore[attr-defined]
    assert newest["msg"] == f"s{_QUEUE_CAPACITY + 9}"


@pytest.mark.asyncio
async def test_drain_sends_frame_first_then_queued_messages() -> None:
    telemetry = Telemetry("ws://x/internal", None)
    telemetry.publish_frame(Frame(b"x"))
    telemetry.publish_status("hello")

    sent: list[dict[str, object]] = []

    class FakeSocket:
        async def send(self, message: str) -> None:
            sent.append(json.loads(message))

    drain = asyncio.create_task(telemetry._drain(FakeSocket()))
    await asyncio.sleep(0.01)
    telemetry._closed = True
    telemetry._work.set()
    await asyncio.wait_for(drain, timeout=1.0)

    assert sent[0]["type"] == "frame"
    assert any(m.get("type") == "status" and m.get("msg") == "hello" for m in sent)


@pytest.mark.asyncio
async def test_drain_coalesces_to_the_newest_frame_under_backlog() -> None:
    # The headline contract: frames produced faster than they are sent collapse
    # to the newest — exactly one frame crosses the wire per drain, and it's B.
    telemetry = Telemetry("ws://x/internal", None)
    telemetry.publish_frame(Frame(b"A"))
    telemetry.publish_frame(Frame(b"B"))

    sent: list[dict[str, object]] = []

    class FakeSocket:
        async def send(self, message: str) -> None:
            sent.append(json.loads(message))

    drain = asyncio.create_task(telemetry._drain(FakeSocket()))
    await asyncio.sleep(0.01)
    telemetry._closed = True
    telemetry._work.set()
    await asyncio.wait_for(drain, timeout=1.0)

    frames = [m for m in sent if m.get("type") == "frame"]
    assert len(frames) == 1
    assert base64.b64decode(frames[0]["jpeg_b64"]) == b"B"
