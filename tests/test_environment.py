"""Tests for the VizDoom ZMQ adapter, with the socket faked out.

These pin the wire contract: the op names and ``action.value``/``tics`` we send,
the `GameState` we parse back, and that a server error becomes an exception.
"""

from __future__ import annotations

from typing import Any

import msgpack
import pytest

from doomma.action import Action
from doomma.environment import VizDoomClient

pytestmark = pytest.mark.asyncio


class FakeSocket:
    """A ZMQ-socket stand-in that captures sends and returns a canned reply."""

    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.sent: list[dict[str, Any]] = []

    def send(self, payload: bytes) -> None:
        self.sent.append(msgpack.unpackb(payload, raw=False))

    def recv(self) -> bytes:
        return msgpack.packb(self.reply, use_bin_type=True)

    def close(self, linger: int = 0) -> None:
        pass


def _client(reply: dict[str, Any]) -> tuple[VizDoomClient, FakeSocket]:
    client = VizDoomClient("tcp://vizdoom:5555")
    socket = FakeSocket(reply)
    client._sock = socket  # bypass the real ZMQ socket for the test
    return client, socket


async def test_reset_parses_a_game_state() -> None:
    client, _ = _client(
        {"ok": True, "frame_jpeg": b"jpg", "tic": 5, "variables": {"HEALTH": 80.0}}
    )
    state = await client.reset()
    assert state.frame == b"jpg"
    assert state.tic == 5
    assert state.variables == {"HEALTH": 80.0}


async def test_step_sends_action_value_and_tics() -> None:
    client, socket = _client({"ok": True, "done": True})
    state = await client.step(Action.TURN_LEFT, tics=3)
    assert socket.sent[-1] == {"op": "step", "action": "TURN_LEFT", "tics": 3}
    # `done` is normalized into the terminal flag.
    assert state.terminal is True


async def test_ping_true_on_success_false_on_error() -> None:
    ok_client, _ = _client({"ok": True, "pong": True})
    assert await ok_client.ping() is True

    bad_client, _ = _client({"ok": False, "error": "boom"})
    assert await bad_client.ping() is False


async def test_server_error_raises() -> None:
    client, _ = _client({"ok": False, "error": "scenario not found"})
    with pytest.raises(RuntimeError, match="scenario not found"):
        await client.reset()
