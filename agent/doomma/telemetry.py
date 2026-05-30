"""Telemetry adapter: the `TelemetrySink` that feeds the dashboard.

The agent narrates over a single internal WebSocket to the dashboard, which
re-broadcasts to browsers and keeps the latest JPEG for the MJPEG stream.

Two delivery disciplines run side by side: frames *coalesce* — only the newest
is ever sent, because the agent produces them faster than a browser renders —
while every status/decision/state message is *queued and sent in order*. The
publisher buffers locally and reconnects on its own if the dashboard blips.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Protocol, TextIO

import websockets
from websockets.exceptions import ConnectionClosed

from doomma.decision import Decision
from doomma.observation import GameState
from doomma.perception import Frame

log = logging.getLogger(__name__)

_QUEUE_CAPACITY = 512
# Per wake-up, send the newest frame then at most this many queued messages, so
# one burst can't starve reconnection/backpressure handling.
_MAX_MESSAGES_PER_DRAIN = 64
_MAX_WS_MESSAGE_BYTES = 16 * 1024 * 1024
_MAX_BACKOFF_S = 10.0


class _Sendable(Protocol):
    """The slice of a WebSocket connection the sender needs (version-agnostic)."""

    async def send(self, message: str) -> None: ...


def _coerce_int(value: float) -> float | int:
    """Drop the ``.0`` from whole-number game variables; leave the rest alone."""
    return int(value) if abs(value - int(value)) < 1e-6 else value


class Telemetry:
    """A `TelemetrySink` that publishes to the dashboard's internal WebSocket."""

    def __init__(self, ws_url: str, jsonl_path: str | None) -> None:
        self.ws_url = ws_url
        self._jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._jsonl: TextIO | None = None
        if self._jsonl_path is not None:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            # Line-buffered append; the dashboard does its own retention.
            self._jsonl = self._jsonl_path.open("a", buffering=1, encoding="utf-8")

        self._latest_frame: dict[str, Any] | None = None
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(
            maxsize=_QUEUE_CAPACITY
        )
        self._work = asyncio.Event()
        self._closed = False
        self._sender: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start the background sender that delivers buffered telemetry."""
        self._sender = asyncio.create_task(self._sender_loop(), name="telemetry-sender")

    async def close(self) -> None:
        """Stop the sender and close the JSONL log."""
        self._closed = True
        self._work.set()
        if self._sender is not None:
            self._sender.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._sender
        if self._jsonl is not None:
            self._jsonl.close()

    # --- semantic publish API ----------------------------------------------- #

    def publish_status(self, message: str) -> None:
        """Emit a lifecycle/heartbeat note."""
        self._enqueue({"type": "status", "msg": message})

    def publish_decision(self, decision: Decision, *, raw_max: int) -> None:
        """Emit a per-tick decision record (also appended to the JSONL log)."""
        self._enqueue({"type": "decision", **decision.to_record(raw_max=raw_max)})

    def publish_game_state(self, state: GameState) -> None:
        """Emit the current tic, reward, and HUD variables."""
        self._enqueue(
            {
                "type": "state",
                # The episode-ending observation has no live tic; report it as
                # null (not 0) so the dashboard renders a dash on that frame.
                "tic": None if state.terminal else state.tic,
                "total_reward": state.total_reward,
                "variables": {
                    name: _coerce_int(value) for name, value in state.variables.items()
                },
            }
        )

    def publish_frame(self, frame: Frame) -> None:
        """Offer the latest frame; older un-sent frames are dropped."""
        self._latest_frame = {
            "type": "frame",
            "jpeg_b64": base64.b64encode(frame).decode("ascii"),
            "ts": time.time(),
        }
        self._work.set()

    # --- internals ---------------------------------------------------------- #

    def _enqueue(self, message: dict[str, Any]) -> None:
        """Stamp, persist (decisions only), and queue a non-frame message."""
        message = {"ts": time.time(), **message}
        if self._jsonl is not None and message.get("type") == "decision":
            try:
                self._jsonl.write(json.dumps(message) + "\n")
            except Exception:
                log.exception("failed to write jsonl")

        try:
            self._queue.put_nowait(message)
        except asyncio.QueueFull:
            # Decisions arrive at human-readable rates, so overflow is rare; when
            # it happens, drop the oldest to keep the freshest narration moving.
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self._queue.put_nowait(message)
        self._work.set()

    async def _sender_loop(self) -> None:
        backoff = 1.0
        while not self._closed:
            try:
                async with websockets.connect(
                    self.ws_url,
                    max_size=_MAX_WS_MESSAGE_BYTES,
                    ping_interval=20,
                    ping_timeout=20,
                ) as websocket:
                    log.info("telemetry connected to %s", self.ws_url)
                    backoff = 1.0
                    await self._drain(websocket)
            except (OSError, ConnectionClosed) as exc:
                if self._closed:
                    return
                log.warning("telemetry disconnected (%s); retry in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, _MAX_BACKOFF_S)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("telemetry sender failed; retry in %.1fs", backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, _MAX_BACKOFF_S)

    async def _drain(self, websocket: _Sendable) -> None:
        """Send the newest frame first, then the queued messages, in order."""
        while not self._closed:
            await self._work.wait()
            self._work.clear()

            if self._latest_frame is not None:
                frame, self._latest_frame = self._latest_frame, None
                await websocket.send(json.dumps(frame))

            sent = 0
            while not self._queue.empty() and sent < _MAX_MESSAGES_PER_DRAIN:
                await websocket.send(json.dumps(self._queue.get_nowait()))
                sent += 1


def telemetry_ws_url(http_url: str) -> str:
    """Convert ``http(s)://host:port`` to the dashboard's ``ws(s)://…/internal``."""
    for scheme, ws_scheme in (("https://", "wss://"), ("http://", "ws://")):
        if http_url.startswith(scheme):
            return ws_scheme + http_url[len(scheme) :].rstrip("/") + "/internal"
    return http_url.rstrip("/") + "/internal"


def default_url_from_env() -> str:
    """The internal telemetry URL derived from ``DASHBOARD_URL``."""
    return telemetry_ws_url(os.environ.get("DASHBOARD_URL", "http://dashboard:8080"))
