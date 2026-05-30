"""Render a self-contained demo GIF from the live dashboard.

Runs inside the agent container and observes exactly what a browser sees:

* MJPEG:   ``/stream.mjpg``
* WS JSON: ``/telemetry`` (decisions, game state, status, ollama log)

The output is a sped-up GIF that looks like a dashboard playback — a lightweight
share artifact. It mirrors the *current* single-model dashboard: one action, one
latency, the model's reasoning, and the game/ollama logs. (The polished vertical
reel for social lives in ``scripts/capture_reel.py``.)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import websockets
from PIL import Image, ImageDraw, ImageFont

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


def _fmt_ts(ts: float | None) -> str:
    if ts is None:
        return "--:--:--.---"
    millis = int((ts - int(ts)) * 1000)
    return time.strftime("%H:%M:%S", time.localtime(ts)) + f".{millis:03d}"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSansMono.ttf", "Menlo.ttc"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


@dataclass(slots=True)
class DashboardState:
    """The latest telemetry, accumulated as messages arrive."""

    model: str = "gemma"
    action: str = "—"
    latency_ms: float | None = None
    thinking: str = ""
    tic: str = "—"
    health: str = "—"
    armor: str = "—"
    ammo: str = "—"
    reward: str = "—"
    kills: str = "—"
    decision_log: deque[str] = field(default_factory=lambda: deque(maxlen=28))
    ollama_log: deque[str] = field(default_factory=lambda: deque(maxlen=22))
    latest_jpeg: bytes | None = None
    decision_times: deque[float] = field(default_factory=lambda: deque(maxlen=512))


def update_state(state: DashboardState, msg: dict[str, Any]) -> None:
    """Fold one telemetry message into the accumulated dashboard state."""
    match msg.get("type"):
        case "decision":
            action = str(msg.get("action") or "—")
            state.action = action
            state.latency_ms = (
                float(msg["latency_ms"]) if msg.get("latency_ms") is not None else None
            )
            if msg.get("model"):
                state.model = str(msg["model"])
            if msg.get("thinking"):
                state.thinking = str(msg["thinking"])
            note = str(msg.get("note") or "").strip()
            latency = (
                f"  {round(float(msg['latency_ms']))} ms"
                if msg.get("latency_ms") is not None
                else ""
            )
            suffix = f"  {note}" if note else ""
            state.decision_log.append(
                f"{_fmt_ts(msg.get('ts'))} {action}{suffix}{latency}"
            )
            if msg.get("ts") is not None:
                state.decision_times.append(float(msg["ts"]))
        case "state":
            variables = msg.get("variables") or {}
            state.tic = str(msg.get("tic", "—"))
            state.health = str(variables.get("HEALTH", "—"))
            state.armor = str(variables.get("ARMOR", "—"))
            state.ammo = str(
                variables.get("SELECTED_WEAPON_AMMO", variables.get("AMMO2", "—"))
            )
            state.kills = str(variables.get("KILLCOUNT", "—"))
            reward = msg.get("total_reward")
            state.reward = f"{float(reward):.1f}" if reward is not None else "—"
        case "status":
            state.decision_log.append(
                f"{_fmt_ts(msg.get('ts'))} status  {msg.get('msg', '')}"
            )
        case "ollama_log":
            state.ollama_log.append(f"{_fmt_ts(msg.get('ts'))} {msg.get('line', '')}")


def _extract_jpeg_parts(buffer: bytes) -> tuple[list[bytes], bytes]:
    """Split an MJPEG byte buffer into complete JPEGs and the trailing remainder."""
    parts: list[bytes] = []
    while True:
        start = buffer.find(_MJPEG_BOUNDARY)
        if start == -1:
            return parts, buffer[-65536:]
        nxt = buffer.find(_MJPEG_BOUNDARY, start + len(_MJPEG_BOUNDARY))
        if nxt == -1:
            return parts, buffer[start:]
        part = buffer[start:nxt]
        header_end = part.find(b"\r\n\r\n")
        if header_end != -1 and (jpeg := part[header_end + 4 :].strip()):
            parts.append(jpeg)
        buffer = buffer[nxt:]


async def consume_telemetry(state: DashboardState) -> None:
    """Fold every telemetry message into ``state`` until the socket closes."""
    async with websockets.connect(
        _telemetry_ws_url(), max_size=_MAX_WS_MESSAGE_BYTES
    ) as ws:
        async for raw in ws:
            try:
                update_state(state, json.loads(raw))
            except (TypeError, ValueError):
                continue


async def consume_mjpeg(state: DashboardState) -> None:
    """Track the latest MJPEG frame in ``state`` until the stream ends."""
    url = _http_base() + "/stream.mjpg"
    # The read timeout is None by design — an MJPEG stream never "completes".
    async with (
        httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=None)) as client,
        client.stream("GET", url) as response,
    ):
        response.raise_for_status()
        buffer = b""
        async for chunk in response.aiter_bytes():
            buffer += chunk
            frames, buffer = _extract_jpeg_parts(buffer)
            if frames:
                state.latest_jpeg = frames[-1]


def _fit_into(image: Image.Image, width: int, height: int) -> Image.Image:
    scale = min(width / image.width, height / image.height)
    target = image.resize(
        (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    )
    canvas = Image.new("RGB", (width, height), "#000000")
    canvas.paste(target, ((width - target.width) // 2, (height - target.height) // 2))
    return canvas


def _draw_panel(
    draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, title: str
) -> None:
    draw.rounded_rectangle(
        (x, y, x + w, y + h), radius=8, fill="#16161a", outline="#26262d", width=1
    )
    draw.text((x + 16, y + 16), title.upper(), fill="#8a8a93", font=_load_font(18))


def _draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    width: int,
    *,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    fill: str,
    line_height: int,
    max_lines: int,
) -> None:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=font)[2] <= width:
            current = candidate
        else:
            lines.append(current)
            current = word
        if len(lines) >= max_lines:
            break
    if current and len(lines) < max_lines:
        lines.append(current)
    for i, line in enumerate(lines[:max_lines]):
        draw.text((x, y + i * line_height), line, fill=fill, font=font)


def render_dashboard_frame(state: DashboardState, size: tuple[int, int]) -> Image.Image:
    """Compose one dashboard-playback frame from the accumulated state."""
    width, height = size
    img = Image.new("RGB", size, "#0e0e10")
    draw = ImageDraw.Draw(img)
    font_header = _load_font(22)
    font_body = _load_font(16)
    font_small = _load_font(13)

    draw.rectangle((0, 0, width, 52), fill="#111113", outline="#26262d", width=1)
    draw.text((20, 14), "doomma", fill="#e6e6e6", font=font_header)
    draw.text((150, 16), "connected", fill="#6ddb8f", font=font_body)
    recent = sum(1 for t in state.decision_times if time.time() - t < 1.0)
    draw.text((width - 110, 16), f"{recent} dec/s", fill="#8a8a93", font=font_small)

    gutter, top = 16, 64
    video_w = int(width * 0.40)
    stats_w = int(width * 0.23)
    side_w = width - video_w - stats_w - gutter * 4
    panel_h = height - top - 20
    video_x = gutter
    stats_x = video_x + video_w + gutter
    side_x = stats_x + stats_w + gutter

    _draw_panel(draw, video_x, top, video_w, panel_h, "Live frame")
    _draw_panel(draw, stats_x, top, stats_w, panel_h, "Status")
    side_top_h = int(panel_h * 0.62)
    side_bottom_h = panel_h - side_top_h - gutter
    _draw_panel(draw, side_x, top, side_w, side_top_h, "Decision log")
    _draw_panel(
        draw, side_x, top + side_top_h + gutter, side_w, side_bottom_h, "Ollama log"
    )

    if state.latest_jpeg:
        frame = Image.open(io.BytesIO(state.latest_jpeg)).convert("RGB")
        img.paste(
            _fit_into(frame, video_w - 24, panel_h - 44), (video_x + 12, top + 36)
        )

    sy = top + 50
    draw.text((stats_x + 16, sy), "LAST ACTION", fill="#8a8a93", font=font_body)
    sy += 26
    latency = "" if state.latency_ms is None else f"  {round(state.latency_ms)} ms"
    draw.text(
        (stats_x + 16, sy), state.action + latency, fill="#f5f5f5", font=font_header
    )
    sy += 42

    draw.text((stats_x + 16, sy), "GAME STATE", fill="#8a8a93", font=font_body)
    sy += 26
    for key, value in (
        ("tic", state.tic),
        ("health", state.health),
        ("armor", state.armor),
        ("ammo", state.ammo),
        ("kills", state.kills),
        ("reward", state.reward),
    ):
        draw.text(
            (stats_x + 16, sy), f"{key:<7} {value}", fill="#e6e6e6", font=font_body
        )
        sy += 26
    sy += 10

    draw.text((stats_x + 16, sy), "REASONING", fill="#8a8a93", font=font_body)
    sy += 26
    box_w = stats_w - 32
    box_h = panel_h - (sy - top) - 20
    draw.rounded_rectangle(
        (stats_x + 16, sy, stats_x + 16 + box_w, sy + box_h),
        radius=6,
        fill="#0a0a0d",
        outline="#26262d",
    )
    _draw_wrapped_text(
        draw,
        state.thinking or "—",
        stats_x + 26,
        sy + 10,
        box_w - 20,
        font=font_small,
        fill="#9fb6ff",
        line_height=18,
        max_lines=max(1, box_h // 18 - 1),
    )

    log_y = top + 46
    for line in list(state.decision_log)[-28:]:
        draw.text((side_x + 14, log_y), line, fill="#e6e6e6", font=font_small)
        log_y += 18
        if log_y > top + side_top_h - 20:
            break

    ollama_y = top + side_top_h + gutter + 46
    for line in list(state.ollama_log)[-16:]:
        draw.text((side_x + 14, ollama_y), line, fill="#9fe7b8", font=font_small)
        ollama_y += 18
        if ollama_y > top + side_top_h + gutter + side_bottom_h - 18:
            break

    draw.text(
        (20, height - 18),
        "localhost:8080  •  MJPEG + telemetry",
        fill="#8a8a93",
        font=font_small,
    )
    return img


async def _shutdown(tasks: list[asyncio.Task[None]]) -> None:
    """Cancel the consumer tasks and await them, swallowing the teardown errors.

    Awaiting a cancelled task re-raises ``CancelledError`` — which is a
    ``BaseException``, so ``suppress(Exception)`` alone would let it escape and
    abort the caller before the GIF is written.
    """
    for task in tasks:
        task.cancel()
    for task in tasks:
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


async def capture(args: argparse.Namespace) -> int:
    """Stream the dashboard, render frames, and save the GIF."""
    state = DashboardState()
    consumers = [
        asyncio.create_task(consume_mjpeg(state), name="mjpeg"),
        asyncio.create_task(consume_telemetry(state), name="telemetry"),
    ]

    start = time.monotonic()
    while state.latest_jpeg is None and time.monotonic() - start < 20.0:
        await asyncio.sleep(0.2)
    if state.latest_jpeg is None:
        await _shutdown(consumers)
        return 1

    frames: list[Image.Image] = []
    try:
        capture_started = time.monotonic()
        while time.monotonic() - capture_started < args.duration:
            frames.append(render_dashboard_frame(state, (args.width, args.height)))
            await asyncio.sleep(args.interval)
    finally:
        await _shutdown(consumers)

    if not frames:
        return 1

    duration_ms = max(30, int(args.interval * 1000 / max(args.speedup, 0.1)))
    palette_frames = [
        f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in frames
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    palette_frames[0].save(
        output,
        save_all=True,
        append_images=palette_frames[1:],
        loop=0,
        duration=duration_ms,
        optimize=False,
        disposal=2,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "frames": len(frames),
                "duration_s": args.duration,
                "interval_s": args.interval,
                "speedup": args.speedup,
                "gif_frame_duration_ms": duration_ms,
                "output": str(output),
            },
            indent=2,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the demo-GIF capture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=90.0)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--speedup", type=float, default=8.0)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--output", default="/tmp/doomma-demo.gif")
    return parser.parse_args()


def main() -> int:
    """Capture the demo GIF; exit non-zero if no frames were produced."""
    return asyncio.run(capture(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
