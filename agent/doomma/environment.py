"""VizDoom adapter: the `Environment` backed by the ZMQ server.

ZMQ REQ/REP is strictly one in-flight request per socket, so we serialize
send/recv pairs with a lock and run the blocking socket I/O in a worker thread
to keep the event loop responsive. Throughput is ample — the agent issues at
most a few requests per game tick. Replies cross into the typed domain as a
`GameState` immediately.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import msgpack
import zmq

from doomma.action import Action
from doomma.observation import GameState

log = logging.getLogger(__name__)

# Bounded so the agent never hangs forever if the server disappears mid-game.
_RECV_TIMEOUT_MS = 15_000
_SEND_TIMEOUT_MS = 5_000


class VizDoomClient:
    """An `Environment` that talks to the VizDoom server over ZMQ + msgpack."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.RCVTIMEO, _RECV_TIMEOUT_MS)
        self._sock.setsockopt(zmq.SNDTIMEO, _SEND_TIMEOUT_MS)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(endpoint)
        self._lock = asyncio.Lock()

    async def close(self) -> None:
        """Close the socket."""
        async with self._lock:
            self._sock.close(linger=0)

    async def ping(self) -> bool:
        """Return whether the server answered a ping."""
        # Any failure here just means "not reachable yet" during startup.
        try:
            await self._call({"op": "ping"})
        except Exception:
            return False
        return True

    async def reset(self) -> GameState:
        """Start a fresh episode and return its first observation."""
        return GameState.from_reply(await self._call({"op": "reset"}))

    async def get_state(self) -> GameState:
        """Return the current observation without advancing the game."""
        return GameState.from_reply(await self._call({"op": "get_state"}))

    async def step(self, action: Action, tics: int) -> GameState:
        """Apply ``action`` for ``tics`` game tics and return the result."""
        reply = await self._call({"op": "step", "action": action.value, "tics": tics})
        return GameState.from_reply(reply)

    async def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        """Send one request and return the reply, raising on a server error."""
        payload = msgpack.packb(request, use_bin_type=True)

        def _round_trip() -> dict[str, Any]:
            self._sock.send(payload)
            reply: dict[str, Any] = msgpack.unpackb(self._sock.recv(), raw=False)
            return reply

        async with self._lock:
            reply = await asyncio.to_thread(_round_trip)
        if not reply.get("ok", False):
            raise RuntimeError(f"vizdoom error: {reply.get('error')!r}")
        return reply
