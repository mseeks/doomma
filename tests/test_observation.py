from __future__ import annotations

from doomma.observation import GameState


def test_parses_a_live_reply() -> None:
    reply = {
        "ok": True,
        "terminal": False,
        "frame_jpeg": b"jpeg-bytes",
        "tic": 42,
        "variables": {"HEALTH": 80.0},
        "total_reward": 3.5,
    }
    state = GameState.from_reply(reply)
    assert state.frame == b"jpeg-bytes"
    assert state.tic == 42
    assert state.total_reward == 3.5
    assert state.variables == {"HEALTH": 80.0}
    assert state.terminal is False


def test_terminal_when_either_flag_is_set() -> None:
    assert GameState.from_reply({"terminal": True}).terminal is True
    # The step that ends an episode reports `done` rather than `terminal`.
    assert GameState.from_reply({"done": True}).terminal is True
    assert GameState.from_reply({}).terminal is False


def test_absent_frame_becomes_none() -> None:
    assert GameState.from_reply({"frame_jpeg": None}).frame is None
    assert GameState.from_reply({}).frame is None


def test_defaults_when_fields_missing() -> None:
    state = GameState.from_reply({})
    assert state.tic == 0
    assert state.total_reward == 0.0
    assert state.variables == {}
