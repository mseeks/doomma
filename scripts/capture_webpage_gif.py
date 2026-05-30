#!/usr/bin/env python3
"""Capture the real dashboard web page and convert it to a sped-up GIF.

This script runs on the host, not in a container. It uses Playwright to render
http://localhost:8080 exactly like the browser and ffmpeg to assemble a GIF.
The helper shell script creates/uses artifacts/.capture-venv and installs the
browser runtime if needed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import time
from pathlib import Path

from playwright.async_api import async_playwright


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the web-page GIF capture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--output", default="artifacts/doomma-web-demo.gif")
    parser.add_argument("--duration", type=float, default=90.0)
    parser.add_argument("--capture-fps", type=float, default=2.0)
    parser.add_argument("--speedup", type=float, default=6.0)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--workdir", default="artifacts/web-capture-frames")
    parser.add_argument("--keep-frames", action="store_true")
    return parser.parse_args()


async def capture_frames(args: argparse.Namespace, frames_dir: Path) -> int:
    """Screenshot the dashboard page at a steady cadence into frames_dir."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    interval = 1.0 / max(args.capture_fps, 0.1)
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(
            viewport={"width": args.width, "height": args.height}, device_scale_factor=1
        )
        await page.goto(args.url, wait_until="networkidle", timeout=30_000)
        # Let websocket + MJPEG settle and force the page to the latest log tail.
        await page.wait_for_timeout(2000)
        started = time.monotonic()
        frame_idx = 0
        while time.monotonic() - started < args.duration:
            await page.screenshot(
                path=str(frames_dir / f"frame_{frame_idx:05d}.png"), full_page=False
            )
            frame_idx += 1
            elapsed = time.monotonic() - started
            next_capture = frame_idx * interval
            await page.wait_for_timeout(max(0, int((next_capture - elapsed) * 1000)))
        await browser.close()
        return frame_idx


def build_gif(
    frames_dir: Path, output: Path, *, capture_fps: float, speedup: float
) -> None:
    """Build a sped-up, palette-optimized GIF from the captured frames."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg not found; install ffmpeg or use "
            "scripts/capture_demo_gif.sh fallback"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    playback_fps = max(1.0, capture_fps * speedup)
    palette = frames_dir / "palette.png"
    pattern = str(frames_dir / "frame_%05d.png")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-framerate",
            str(capture_fps),
            "-i",
            pattern,
            "-vf",
            f"fps={playback_fps},scale={-1}:{-1}:flags=lanczos,palettegen=stats_mode=diff",
            str(palette),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-framerate",
            str(capture_fps),
            "-i",
            pattern,
            "-i",
            str(palette),
            "-lavfi",
            f"fps={playback_fps},scale={-1}:{-1}:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5",
            "-loop",
            "0",
            str(output),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def main_async() -> int:
    """Capture dashboard frames and assemble them into the output GIF."""
    args = parse_args()
    frames_dir = Path(args.workdir)
    if frames_dir.exists() and not args.keep_frames:
        shutil.rmtree(frames_dir)
    frame_count = await capture_frames(args, frames_dir)
    if frame_count <= 0:
        raise RuntimeError("no frames captured")
    output = Path(args.output)
    build_gif(frames_dir, output, capture_fps=args.capture_fps, speedup=args.speedup)
    if not args.keep_frames:
        shutil.rmtree(frames_dir, ignore_errors=True)
    print(
        json.dumps(
            {
                "ok": True,
                "mode": "real-webpage",
                "url": args.url,
                "frames": frame_count,
                "duration_s": args.duration,
                "capture_fps": args.capture_fps,
                "speedup": args.speedup,
                "output": str(output),
                "bytes": output.stat().st_size,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async()))
