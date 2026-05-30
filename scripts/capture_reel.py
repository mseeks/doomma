#!/usr/bin/env python3
"""Capture the vertical /reel view and produce a LinkedIn-ready MP4.

Runs on the host (not in a container). Pipeline:

  1. Playwright records http://localhost:8080/reel at 1080x1920 in real time,
     while tapping the page's own /telemetry WebSocket to log when each
     decision (and which action) lands — used to sync sound effects.
  2. ffmpeg speeds the recording up (so the slow 31B play looks like real
     gameplay), normalizes to 1080x1920 / 30fps / H.264.
  3. A 2 s title-card hook (screenshot of /bumper) is rendered with a fade and
     prepended as the front buffer.
  4. A procedural score (atmospheric drone + a riser into the "drop") plus
     per-action SFX (a blip per decision, a thump on SHOOT) is synthesized to
     match the final timeline, loudness-normalized, and muxed in.

The helper shell script (scripts/capture_reel.sh) creates artifacts/.capture-venv
and installs playwright + numpy + the chromium runtime if needed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import itertools
import json
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
from playwright.async_api import async_playwright

SR = 48_000  # audio sample rate


# --------------------------------------------------------------------------- #
# args
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the reel capture pipeline."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--output", default="artifacts/doomma-linkedin.mp4")
    p.add_argument(
        "--duration",
        type=float,
        default=240.0,
        help="seconds of real-time gameplay to record",
    )
    p.add_argument(
        "--episode",
        action="store_true",
        help="capture one full episode: record until death and trim to "
        "spawn→death (between two resets)",
    )
    p.add_argument(
        "--max-duration",
        type=float,
        default=600.0,
        help="safety cap for --episode recording (s)",
    )
    p.add_argument(
        "--speedup", type=float, default=10.0, help="playback speed multiplier"
    )
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1920)
    p.add_argument("--bumper-seconds", type=float, default=2.0)
    p.add_argument(
        "--settle-ms",
        type=int,
        default=1800,
        help="wait after load before counting decisions",
    )
    p.add_argument("--workdir", default="artifacts/reel-work")
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="reuse the recording already in --workdir (skip recording) "
        "— re-derive at a new --speedup",
    )
    p.add_argument(
        "--minterpolate",
        action="store_true",
        help="motion-interpolate the sped-up game (smoother, slower, can smear)",
    )
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--keep-work", action="store_true")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# stage 1: record /reel + tap telemetry for decision timing
# --------------------------------------------------------------------------- #
async def record_session(args, workdir: Path):
    """Record /reel and the bumper, tapping telemetry for decision timing."""
    decisions: list[dict] = []
    resets: list[dict] = []  # live episode boundaries (a reset = death/spawn)
    rec_t0 = 0.0
    stop_evt = asyncio.Event()

    def is_backlog(ts) -> bool:
        # The dashboard replays history on connect; ignore anything older than
        # the recording start so we only react to live events.
        return ts is not None and ts <= rec_t0 + args.settle_ms / 1000.0

    def on_frame(payload):
        try:
            if isinstance(payload, (bytes, bytearray)):
                payload = payload.decode("utf-8", "ignore")
            msg = json.loads(payload)
        except Exception:
            return
        mtype = msg.get("type")
        if mtype == "decision":
            if is_backlog(msg.get("ts")):
                return
            decisions.append(
                {"recv": time.time(), "action": msg.get("action") or "NOOP"}
            )
        elif mtype == "status" and "reset" in str(msg.get("msg", "")).lower():
            if is_backlog(msg.get("ts")):
                return
            resets.append({"recv": time.time()})
            # In episode mode, stop once we've seen a full episode: the first
            # reset is the spawn boundary, the second is the death that ends it.
            if args.episode and len(resets) >= 2:
                stop_evt.set()

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=True, args=["--force-color-profile=srgb"]
        )

        # --- bumper screenshot in a throwaway (non-recorded) context ---
        bctx = await browser.new_context(
            viewport={"width": args.width, "height": args.height}, device_scale_factor=1
        )
        bpage = await bctx.new_page()
        await bpage.goto(args.url + "/bumper", wait_until="networkidle", timeout=30_000)
        await bpage.wait_for_timeout(400)
        bumper_png = workdir / "bumper.png"
        await bpage.screenshot(
            path=str(bumper_png),
            clip={"x": 0, "y": 0, "width": args.width, "height": args.height},
        )
        await bctx.close()

        # --- recorded reel session ---
        ctx = await browser.new_context(
            viewport={"width": args.width, "height": args.height},
            device_scale_factor=1,
            record_video_dir=str(workdir),
            record_video_size={"width": args.width, "height": args.height},
        )
        rec_t0 = time.time()  # ~ video t=0
        page = await ctx.new_page()
        page.on("websocket", lambda ws: ws.on("framereceived", on_frame))
        await page.goto(
            f"{args.url}/reel?speed={args.speedup}",
            wait_until="domcontentloaded",
            timeout=30_000,
        )
        await page.wait_for_timeout(args.settle_ms)
        video = page.video
        if args.episode:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop_evt.wait(), timeout=args.max_duration)
            await page.wait_for_timeout(800)  # brief tail past the death
        else:
            await asyncio.sleep(args.duration)
        await ctx.close()  # finalizes the webm
        webm = Path(await video.path())
        await browser.close()

    return webm, bumper_png, decisions, rec_t0, resets


# --------------------------------------------------------------------------- #
# ffmpeg helpers
# --------------------------------------------------------------------------- #
def run(cmd: list[str]) -> None:
    """Run a subprocess command, raising with output tail on failure."""
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-25:])
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd[:3])} …\n{tail}"
        )


def ffprobe_duration(path: Path) -> float:
    """Return the duration in seconds of a media file via ffprobe."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(out.stdout.strip())


def pick_episode(resets: list[dict], rec_t0: float, raw_dur: float):
    """Pick the longest complete episode between two consecutive resets.

    The widest gap between two consecutive resets (each reset is a death/spawn
    boundary), in webm-seconds. None if < 2 resets.
    """
    bounds = sorted(r["recv"] - rec_t0 for r in resets)
    bounds = [b for b in bounds if 0.0 <= b <= raw_dur]
    best = None
    for a, b in itertools.pairwise(bounds):
        if best is None or (b - a) > (best[1] - best[0]):
            best = (a, b)
    return best


def build_gameplay(
    webm: Path,
    out: Path,
    *,
    speed: float,
    fps: int,
    w: int,
    h: int,
    minterp: bool,
    start: float = 0.0,
    dur: float | None = None,
) -> None:
    """Speed up, normalize, and re-encode the recorded gameplay segment."""
    motion = (
        f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1"
        if minterp
        else f"fps={fps}"
    )
    vf = (
        f"setpts=PTS/{speed},{motion},"
        f"scale={w}:{h}:flags=lanczos,setsar=1,format=yuv420p"
    )
    seek = (
        ["-ss", f"{start:.3f}"] if start > 0 else []
    )  # trim to one episode (spawn→death)
    limit = ["-t", f"{dur:.3f}"] if dur else []
    run(
        [
            "ffmpeg",
            "-y",
            *seek,
            "-i",
            str(webm),
            *limit,
            "-vf",
            vf,
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            str(out),
        ]
    )


def build_bumper(
    png: Path, out: Path, *, seconds: float, fps: int, w: int, h: int
) -> None:
    """Render the title-card screenshot into a clip that fades out at the end."""
    fo = max(0.0, seconds - 0.45)
    # No fade-in: the very first frame must be the full title card (a black
    # fade-in would make frame 1 / the thumbnail look broken). Fade out to gameplay.
    vf = f"scale={w}:{h},setsar=1,format=yuv420p,fade=t=out:st={fo:.2f}:d=0.45"
    run(
        [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-t",
            f"{seconds}",
            "-i",
            str(png),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ]
    )


def concat(parts: list[Path], out: Path) -> None:
    """Concatenate video parts, falling back to re-encoding if copy fails."""
    listing = out.parent / "concat.txt"
    listing.write_text(
        "".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8"
    )
    try:
        run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c",
                "copy",
                str(out),
            ]
        )
    except RuntimeError:
        # Fall back to a re-encoding concat if stream copy refuses the join.
        n = len(parts)
        inputs: list[str] = []
        for p in parts:
            inputs += ["-i", str(p)]
        streams = "".join(f"[{i}:v:0]" for i in range(n))
        run(
            [
                "ffmpeg",
                "-y",
                *inputs,
                "-filter_complex",
                f"{streams}concat=n={n}:v=1:a=0[v]",
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                str(out),
            ]
        )


# --------------------------------------------------------------------------- #
# stage: procedural audio (numpy)
# --------------------------------------------------------------------------- #
def _kick(m: int) -> np.ndarray:
    tt = np.arange(m) / SR
    freq = 45.0 + 120.0 * np.exp(-tt * 32.0)  # pitch drop
    body = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-tt * 9.0)
    click = np.random.default_rng(1).standard_normal(m) * np.exp(-tt * 150.0) * 0.5
    return body + click  # click = audible on small speakers


def _hat(m: int) -> np.ndarray:
    tt = np.arange(m) / SR
    nz = np.random.default_rng(2).standard_normal(m)
    return np.diff(nz, prepend=nz[0]) * np.exp(-tt * 80.0)  # high-passed tick


def _blip(m: int, freq: float) -> np.ndarray:
    tt = np.arange(m) / SR
    sig = np.sin(2 * np.pi * freq * tt) + 0.4 * np.sin(2 * np.pi * 2 * freq * tt)
    return sig * np.exp(-tt * 24.0)


def _crack(m: int, seed: int) -> np.ndarray:  # SHOOT
    tt = np.arange(m) / SR
    hp = np.diff(np.random.default_rng(seed).standard_normal(m), prepend=0.0)
    tone = np.sin(2 * np.pi * (120.0 + 420.0 * np.exp(-tt * 12.0)) * tt)
    return (hp * 0.7 + tone * 0.6) * np.exp(-tt * 22.0)


def _saw(freq: float, tt: np.ndarray, harmonics: int = 6) -> np.ndarray:
    out = np.zeros_like(tt)
    for k in range(1, harmonics + 1):
        out += np.sin(2 * np.pi * freq * k * tt) / k
    return out * (2.0 / np.pi)


def synth_audio(path: Path, total: float, bumper: float, events: list[dict]) -> None:
    """Synthesize the procedural score plus per-action SFX to a WAV file."""
    n = int(total * SR)
    t = np.arange(n) / SR
    audio = np.zeros(n, dtype=np.float64)

    def place(sig: np.ndarray, when: float, gain: float = 1.0) -> None:
        s = int(when * SR)
        if s < 0 or s >= n:
            return
        m = min(n - s, len(sig))
        if m > 0:
            audio[s : s + m] += sig[:m] * gain

    # Pad: a dark A-minor chord voiced into the audible band (110-330 Hz, not
    # sub-bass) with a slow swell — body that reads on phone/laptop speakers.
    pad = np.zeros(n)
    for f, a in [(110.0, 0.10), (164.81, 0.07), (220.0, 0.05), (329.63, 0.025)]:
        pad += a * np.sin(2 * np.pi * f * t)
    pad *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.1 * t)
    fi = min(n, int(0.5 * SR))
    pad[:fi] *= np.linspace(0.0, 1.0, fi)
    audio += pad * 0.5

    # Riser through the bumper into a crash + kick "drop" on the cut to gameplay.
    if bumper > 0.3:
        m = int(bumper * SR)
        ramp = np.linspace(0.0, 1.0, m) ** 2.0
        hp = np.diff(np.random.default_rng(11).standard_normal(m), prepend=0.0)
        sweep = np.sin(2 * np.pi * (140.0 + 900.0 * ramp) * t[:m])
        audio[:m] += (hp * 0.18 + sweep * 0.10) * ramp
        crash = np.diff(
            np.random.default_rng(5).standard_normal(int(1.2 * SR)), prepend=0.0
        )
        crash *= np.exp(-np.arange(crash.size) / SR * 5.0)
        place(crash, bumper, 0.45)
        place(_kick(int(0.30 * SR)), bumper, 1.0)

    # Driving kick / hat / bass pulse during the gameplay portion (the "drive"
    # that keeps the reel feeling energetic even when the frame holds).
    bpm, kick, hat = 124.0, _kick(int(0.32 * SR)), _hat(int(0.06 * SR))
    beat = 60.0 / bpm
    roots = [110.0, 87.31, 130.81, 98.00]  # Am - F - C - G feel
    i, when = 0, bumper
    while when < total:
        place(kick, when, 0.85)
        place(hat, when + beat * 0.5, 0.5)
        bm = int(beat * 0.95 * SR)
        btt = np.arange(bm) / SR
        bass = (
            _saw(roots[(i // 4) % len(roots)], btt)
            * np.exp(-btt * 2.5)
            * (1.0 - np.exp(-btt * 80.0))
        )
        place(bass, when, 0.22)
        when += beat
        i += 1

    # SFX synced to the agent's real actions: a bright blip per decision, a
    # broadband "crack" + punch on SHOOT.
    blip_freq = {
        "TURN_LEFT": 740,
        "TURN_RIGHT": 820,
        "STRAFE_LEFT": 680,
        "STRAFE_RIGHT": 900,
        "FORWARD": 1040,
        "BACK": 560,
        "USE": 1240,
        "NOOP": 480,
    }
    for k, ev in enumerate(events):
        if ev["action"] == "SHOOT":
            place(_crack(int(0.30 * SR), 100 + k), ev["tf"], 0.8)
            place(kick, ev["tf"], 0.5)
        else:
            place(
                _blip(int(0.09 * SR), blip_freq.get(ev["action"], 820)), ev["tf"], 0.5
            )

    peak = float(np.max(np.abs(audio))) or 1.0
    audio = (audio / peak) * 0.9
    i16 = (audio * 32767.0).astype("<i2")
    stereo = np.repeat(i16[:, None], 2, axis=1).tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(stereo)


def mux(video: Path, wav: Path, out: Path) -> None:
    """Mux the synthesized audio into the video with loudness normalization."""
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video),
            "-i",
            str(wav),
            # Cut inaudible rumble, lift presence so it reads on phone speakers,
            # normalize loudness for social, then limit to guarantee headroom.
            "-filter:a",
            "highpass=f=40,treble=g=2:f=2800,loudnorm=I=-14:TP=-1.5:LRA=11,alimiter=level=disabled:limit=0.85",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
async def main_async() -> int:
    """Run the full record → speed up → bumper → concat → mux pipeline."""
    args = parse_args()
    workdir = Path(args.workdir)

    if args.rebuild:
        meta = json.loads((workdir / "meta.json").read_text())
        webm = Path(meta["webm"])
        bumper_png = Path(meta["bumper_png"])
        rec_t0 = float(meta["rec_t0"])
        decisions = meta["decisions"]
        resets = meta.get("resets", [])
        print(
            f"[1/5] reusing recording in {workdir} ({len(decisions)} decisions) "
            f"at speed {args.speedup}× …"  # noqa: RUF001
        )
    else:
        if workdir.exists():
            shutil.rmtree(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        mode = "one episode (until death)" if args.episode else f"{args.duration:.0f}s"
        print(f"[1/5] recording {mode} of /reel at {args.width}x{args.height} …")
        webm, bumper_png, decisions, rec_t0, resets = await record_session(
            args, workdir
        )
        # Persist so a KEEP_WORK run can be re-derived / re-trimmed without
        # re-recording.
        (workdir / "meta.json").write_text(
            json.dumps(
                {
                    "webm": str(webm),
                    "bumper_png": str(bumper_png),
                    "rec_t0": rec_t0,
                    "decisions": decisions,
                    "resets": resets,
                }
            )
        )

    raw_dur = ffprobe_duration(webm)
    seg = pick_episode(resets, rec_t0, raw_dur) if args.episode else None
    if seg and seg[1] - seg[0] >= 3.0:
        seg_start, seg_end = seg
        print(
            f"      episode spawn→death = {seg_start:.1f}–{seg_end:.1f}s "  # noqa: RUF001
            f"of {raw_dur:.1f}s recorded"
        )
    elif args.episode and decisions:
        # No spawn→death boundary captured (the agent survived the window). Still
        # trim the warmup lead-in so the clip opens on the fresh spawn / first move.
        seg_start = max(0.0, min(d["recv"] for d in decisions) - rec_t0 - 1.0)
        seg_end = raw_dur
        print(
            f"      no complete episode — trimming warmup → "
            f"{seg_start:.1f}–{seg_end:.1f}s"  # noqa: RUF001
        )
    else:
        seg_start, seg_end = 0.0, raw_dur
    seg_dur = seg_end - seg_start
    sped_dur = seg_dur / args.speedup
    total = args.bumper_seconds + sped_dur
    n_seg = sum(1 for d in decisions if seg_start <= (d["recv"] - rec_t0) <= seg_end)
    print(
        f"      {seg_dur:.1f}s -> {sped_dur:.1f}s sped, {n_seg} decisions; "
        f"total {total:.1f}s"
    )

    print("[2/5] speeding up + normalizing gameplay …")
    gameplay = workdir / "gameplay.mp4"
    build_gameplay(
        webm,
        gameplay,
        speed=args.speedup,
        fps=args.fps,
        w=args.width,
        h=args.height,
        minterp=args.minterpolate,
        start=seg_start,
        dur=seg_dur,
    )

    print("[3/5] rendering 2s title card …")
    bumper_clip = workdir / "bumper.mp4"
    build_bumper(
        bumper_png,
        bumper_clip,
        seconds=args.bumper_seconds,
        fps=args.fps,
        w=args.width,
        h=args.height,
    )

    print("[4/5] concatenating …")
    video_only = workdir / "video.mp4"
    concat([bumper_clip, gameplay], video_only)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.no_audio:
        shutil.copy(video_only, output)
    else:
        print("[5/5] synthesizing score + SFX and muxing …")
        events = [
            {
                "tf": args.bumper_seconds
                + ((d["recv"] - rec_t0) - seg_start) / args.speedup,
                "action": d["action"],
            }
            for d in decisions
            if seg_start <= (d["recv"] - rec_t0) <= seg_end
        ]
        events = [e for e in events if 0 <= e["tf"] < total]
        wav = workdir / "audio.wav"
        synth_audio(wav, total, args.bumper_seconds, events)
        mux(video_only, wav, output)

    final_dur = ffprobe_duration(output)
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(output),
                "bytes": output.stat().st_size,
                "duration_s": round(final_dur, 2),
                "dimensions": f"{args.width}x{args.height}",
                "fps": args.fps,
                "speedup": args.speedup,
                "decisions": len(decisions),
                "audio": not args.no_audio,
            },
            indent=2,
        )
    )

    if not args.keep_work and not args.rebuild:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async()))
