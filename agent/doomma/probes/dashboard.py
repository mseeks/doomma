"""Delivery probe for the browser-facing dashboard endpoints.

Verifies the two paths a browser depends on are alive and fresh:

* ``GET /stream.mjpg`` keeps emitting frame boundaries over time, and
* ``WS /telemetry`` keeps delivering messages.

Run from the agent container (it already has httpx + websockets)::

    python -m doomma.probes.dashboard
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from typing import Any

import httpx
import websockets

_MJPEG_BOUNDARY = b"--frame"
_MAX_WS_MESSAGE_BYTES = 16 * 1024 * 1024


def _http_base() -> str:
    return os.environ.get("DASHBOARD_URL", "http://dashboard:8080").rstrip("/")


def _telemetry_ws_url() -> str:
    base = _http_base()
    for scheme, ws_scheme in (("https://", "wss://"), ("http://", "ws://")):
        if base.startswith(scheme):
            return ws_scheme + base[len(scheme) :] + "/telemetry"
    return base + "/telemetry"


async def probe_mjpeg(duration: float, min_frames: int) -> dict[str, Any]:
    """Count MJPEG frame boundaries delivered over ``duration`` seconds."""
    url = _http_base() + "/stream.mjpg"
    frames = 0
    started = time.monotonic()
    # The read timeout is None by design — an MJPEG stream never "completes".
    async with (
        httpx.AsyncClient(timeout=httpx.Timeout(20.0, read=None)) as client,
        client.stream("GET", url) as response,
    ):
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            frames += chunk.count(_MJPEG_BOUNDARY)
            if time.monotonic() - started >= duration:
                break
    elapsed = max(time.monotonic() - started, 0.001)
    return {
        "ok": frames >= min_frames,
        "kind": "mjpeg",
        "frames": frames,
        "fps": round(frames / elapsed, 2),
        "min_frames": min_frames,
        "duration_s": round(elapsed, 2),
    }


async def probe_telemetry(duration: float, min_messages: int) -> dict[str, Any]:
    """Count telemetry WebSocket messages delivered over ``duration`` seconds."""
    messages = 0
    first_type: str | None = None
    started = time.monotonic()
    async with websockets.connect(
        _telemetry_ws_url(), max_size=_MAX_WS_MESSAGE_BYTES
    ) as ws:
        while time.monotonic() - started < duration:
            remaining = max(0.1, duration - (time.monotonic() - started))
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except TimeoutError:
                break
            messages += 1
            if first_type is None:
                try:
                    first_type = json.loads(raw).get("type")
                except (TypeError, ValueError):
                    first_type = "unparseable"
    elapsed = max(time.monotonic() - started, 0.001)
    return {
        "ok": messages >= min_messages,
        "kind": "telemetry",
        "messages": messages,
        "msgs_per_s": round(messages / elapsed, 2),
        "min_messages": min_messages,
        "first_message_type": first_type,
        "duration_s": round(elapsed, 2),
    }


async def run(args: argparse.Namespace) -> int:
    """Probe both endpoints concurrently and print a combined report."""
    mjpeg, telemetry = await asyncio.gather(
        probe_mjpeg(args.duration, args.min_frames),
        probe_telemetry(args.duration, args.min_messages),
    )
    report = {
        "ok": mjpeg["ok"] and telemetry["ok"],
        "mjpeg": mjpeg,
        "telemetry": telemetry,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the dashboard probe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--min-frames", type=int, default=3)
    parser.add_argument("--min-messages", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(parse_args())))
