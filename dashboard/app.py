"""Dashboard service — the fan-out between the agent and browsers.

* ``WS /internal`` — the **agent** connects here and streams JSON messages
  (``{type: frame|decision|state|status}``).
* ``WS /telemetry`` — browsers connect here for the JSON stream (frame messages
  are filtered out — they arrive via the MJPEG endpoint instead).
* ``GET /stream.mjpg`` — MJPEG stream of the latest frame.
* ``GET /`` — the single-page UI (``static/index.html``).

No persistence: the dashboard exposes the live state of the system. The agent
writes its own JSONL decision log on its side.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL, format="%(asctime)s %(levelname)s dashboard %(message)s"
)
log = logging.getLogger("dashboard")

STATIC_DIR = Path(__file__).resolve().parent / "static"
MJPEG_BOUNDARY = "frame"
OLLAMA_LOG_PATH = Path(os.environ.get("OLLAMA_LOG_PATH", "/app/host_logs/ollama.log"))

_HISTORY_LIMIT = 200
_FRAME_POLL_INTERVAL_S = 0.05
_LOG_POLL_INTERVAL_S = 0.5
_LOG_TAIL_LINES = 40
_LOG_LINE_MAX_CHARS = 600


def mjpeg_part(jpeg: bytes, boundary: str = MJPEG_BOUNDARY) -> bytes:
    """Wrap one JPEG as a ``multipart/x-mixed-replace`` part."""
    return (
        b"--" + boundary.encode() + b"\r\n"
        b"Content-Type: image/jpeg\r\n"
        b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
    )


def read_recent_log_lines(path: Path, max_lines: int = _LOG_TAIL_LINES) -> list[str]:
    """Return the last ``max_lines`` non-blank lines of ``path`` (empty if absent)."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()[-max_lines:]
    except FileNotFoundError:
        return []
    return [line.rstrip() for line in lines if line.strip()]


class Hub:
    """Shared state between the internal (agent) and external (browser) endpoints."""

    def __init__(self) -> None:
        self._frame_jpeg: bytes | None = None
        self._browser_clients: set[WebSocket] = set()
        # A short ring of recent non-frame messages so a freshly connected
        # browser can backfill the decision log immediately.
        self._history: list[dict[str, Any]] = []
        self._lock = asyncio.Lock()

    async def set_frame(self, jpeg: bytes) -> None:
        """Replace the latest frame served over MJPEG."""
        self._frame_jpeg = jpeg

    async def frame_stream(self) -> AsyncIterator[bytes]:
        """Yield MJPEG parts, emitting each new frame once.

        We poll the latest frame at ~20 Hz; browsers throttle MJPEG redraws
        themselves, so pushing faster than the source frame rate is wasted work.
        Frame identity (``id``) is the change signal — a new object means a new
        frame.
        """
        last_id = -1
        while True:
            jpeg = self._frame_jpeg
            if jpeg is not None and id(jpeg) != last_id:
                last_id = id(jpeg)
                yield mjpeg_part(jpeg)
            await asyncio.sleep(_FRAME_POLL_INTERVAL_S)

    async def register_browser(self, ws: WebSocket) -> None:
        """Add a browser client and backfill it with recent history."""
        async with self._lock:
            self._browser_clients.add(ws)
            backlog = list(self._history)
        for msg in backlog:
            with contextlib.suppress(Exception):
                await ws.send_text(json.dumps(msg))

    async def unregister_browser(self, ws: WebSocket) -> None:
        """Drop a browser client."""
        async with self._lock:
            self._browser_clients.discard(ws)

    async def broadcast(self, msg: dict[str, Any]) -> None:
        """Cache (non-frame) and forward a message to all browser clients."""
        if msg.get("type") != "frame":
            self._history.append(msg)
            if len(self._history) > _HISTORY_LIMIT:
                self._history = self._history[-_HISTORY_LIMIT:]

        if not self._browser_clients:
            return
        text = json.dumps(msg)
        dead: list[WebSocket] = []
        for client in list(self._browser_clients):
            try:
                await client.send_text(text)
            except Exception:  # a client that errors on send is gone
                dead.append(client)
        if dead:
            async with self._lock:
                for client in dead:
                    self._browser_clients.discard(client)


hub = Hub()


async def _ollama_log_tail_loop() -> None:
    """Tail the host's ollama.log and broadcast new lines as telemetry."""
    offset = 0
    inode: tuple[int, int] | None = None
    primed = False
    while True:
        try:
            stat = OLLAMA_LOG_PATH.stat()
            current_inode = (stat.st_dev, stat.st_ino)
            if inode != current_inode or offset > stat.st_size:
                inode = current_inode
                if not primed:
                    for line in read_recent_log_lines(OLLAMA_LOG_PATH):
                        await hub.broadcast(
                            {"type": "ollama_log", "line": line, "ts": time.time()}
                        )
                    primed = True
                offset = stat.st_size

            if stat.st_size > offset:
                with OLLAMA_LOG_PATH.open(
                    "r", encoding="utf-8", errors="replace"
                ) as handle:
                    handle.seek(offset)
                    lines = handle.readlines()
                    offset = handle.tell()
                for raw in lines[-100:]:
                    line = raw.rstrip()
                    if line:
                        await hub.broadcast(
                            {
                                "type": "ollama_log",
                                "line": line[-_LOG_LINE_MAX_CHARS:],
                                "ts": time.time(),
                            }
                        )
        except FileNotFoundError:
            pass
        await asyncio.sleep(_LOG_POLL_INTERVAL_S)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Run the ollama-log tailer for the app's lifetime."""
    task = asyncio.create_task(_ollama_log_tail_loop(), name="ollama-log-tail")
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


app = FastAPI(title="doomma dashboard", lifespan=lifespan)


@app.get("/")
async def index() -> FileResponse:
    """Serve the single-page dashboard UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/reel")
async def reel() -> FileResponse:
    """Serve the vertical 9:16 capture view used to record the demo video."""
    return FileResponse(STATIC_DIR / "reel.html")


@app.get("/bumper")
async def bumper() -> FileResponse:
    """Serve the static title-card prepended to the reel as a front buffer."""
    return FileResponse(STATIC_DIR / "bumper.html")


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.get("/stream.mjpg")
async def mjpeg() -> StreamingResponse:
    """Stream the latest frame as MJPEG."""
    headers = {
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Connection": "close",
    }
    return StreamingResponse(
        hub.frame_stream(),
        media_type=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}",
        headers=headers,
    )


@app.websocket("/internal")
async def internal_ws(ws: WebSocket) -> None:
    """Endpoint the agent connects to; frames are kept, everything else fanned out."""
    await ws.accept()
    log.info("agent connected to /internal")
    try:
        while True:
            try:
                msg = json.loads(await ws.receive_text())
            except json.JSONDecodeError:
                log.warning("dropping malformed message")
                continue
            if msg.get("type") == "frame":
                jpeg_b64 = msg.get("jpeg_b64")
                if jpeg_b64:
                    try:
                        await hub.set_frame(base64.b64decode(jpeg_b64))
                    except Exception:  # pragma: no cover - defensive
                        log.exception("bad jpeg payload")
                # Frames never go to browsers over WS — they use the MJPEG path.
                continue
            await hub.broadcast(msg)
    except WebSocketDisconnect:
        log.info("agent disconnected from /internal")


@app.websocket("/telemetry")
async def telemetry_ws(ws: WebSocket) -> None:
    """Endpoint browsers connect to for the JSON telemetry stream."""
    await ws.accept()
    await hub.register_browser(ws)
    try:
        while True:
            # No inbound messages are expected; await to keep the connection open.
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        await hub.unregister_browser(ws)


def main() -> None:
    """Run the dashboard with uvicorn."""
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8080,
        log_level=LOG_LEVEL.lower(),
        access_log=False,
    )


if __name__ == "__main__":
    main()
