from __future__ import annotations

import asyncio

from doomma.tools.demo_capture import (
    DashboardState,
    _extract_jpeg_parts,
    _shutdown,
    update_state,
)


async def test_shutdown_swallows_consumer_cancellation() -> None:
    # Awaiting a cancelled task raises CancelledError (a BaseException); the
    # teardown must absorb it so the GIF still gets written. Regression guard.
    async def forever() -> None:
        await asyncio.sleep(3600)

    tasks = [asyncio.create_task(forever()), asyncio.create_task(forever())]
    await _shutdown(tasks)  # must not raise
    assert all(task.cancelled() for task in tasks)


def test_decision_message_updates_action_and_reasoning() -> None:
    state = DashboardState()
    update_state(
        state,
        {
            "type": "decision",
            "action": "TURN_LEFT",
            "latency_ms": 1234.0,
            "model": "gemma3:12b",
            "thinking": "monster on the left",
            "note": "",
            "ts": 1000.0,
        },
    )
    assert state.action == "TURN_LEFT"
    assert state.latency_ms == 1234.0
    assert state.model == "gemma3:12b"
    assert state.thinking == "monster on the left"
    assert len(state.decision_log) == 1
    assert len(state.decision_times) == 1


def test_state_message_updates_game_stats() -> None:
    state = DashboardState()
    update_state(
        state,
        {
            "type": "state",
            "tic": 42,
            "total_reward": 3.0,
            "variables": {
                "HEALTH": 80,
                "ARMOR": 10,
                "SELECTED_WEAPON_AMMO": 25,
                "KILLCOUNT": 2,
            },
        },
    )
    assert state.tic == "42"
    assert state.health == "80"
    assert state.armor == "10"
    assert state.ammo == "25"
    assert state.kills == "2"
    assert state.reward == "3.0"


def test_ammo_falls_back_to_ammo2() -> None:
    state = DashboardState()
    update_state(state, {"type": "state", "variables": {"AMMO2": 99}})
    assert state.ammo == "99"


def test_ollama_log_message_is_recorded() -> None:
    state = DashboardState()
    update_state(state, {"type": "ollama_log", "line": "loading model", "ts": 1.0})
    assert any("loading model" in line for line in state.ollama_log)


def _mjpeg_part(jpeg: bytes) -> bytes:
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"


def test_extract_jpeg_parts_splits_complete_frames() -> None:
    jpeg1, jpeg2 = b"\xff\xd8one\xff\xd9", b"\xff\xd8two\xff\xd9"
    buffer = _mjpeg_part(jpeg1) + _mjpeg_part(jpeg2) + b"--frame\r\npartial"
    parts, remainder = _extract_jpeg_parts(buffer)
    assert parts == [jpeg1, jpeg2]
    assert remainder.startswith(b"--frame\r\npartial")


def test_extract_jpeg_parts_keeps_incomplete_tail() -> None:
    parts, remainder = _extract_jpeg_parts(b"--frame\r\nno terminator yet")
    assert parts == []
    assert b"no terminator yet" in remainder
