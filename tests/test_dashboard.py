from __future__ import annotations

import pytest

from app import _HISTORY_LIMIT, Hub, mjpeg_part, read_recent_log_lines


class FakeWebSocket:
    """A stand-in for a browser WebSocket that records or fails sends."""

    def __init__(self, *, fail: bool = False) -> None:
        self.sent: list[str] = []
        self.fail = fail

    async def send_text(self, text: str) -> None:
        if self.fail:
            raise RuntimeError("client gone")
        self.sent.append(text)


def test_mjpeg_part_has_multipart_headers_and_payload() -> None:
    part = mjpeg_part(b"JPG", "frame")
    assert part.startswith(b"--frame\r\n")
    assert b"Content-Type: image/jpeg\r\n" in part
    assert b"Content-Length: 3\r\n" in part
    assert part.endswith(b"\r\n\r\nJPG\r\n")


def test_read_recent_log_lines_skips_blanks_and_tails(tmp_path) -> None:
    log = tmp_path / "ollama.log"
    log.write_text("a\n\nb\nc\n")
    assert read_recent_log_lines(log, max_lines=2) == ["b", "c"]


def test_read_recent_log_lines_missing_file_is_empty(tmp_path) -> None:
    assert read_recent_log_lines(tmp_path / "nope.log") == []


@pytest.mark.asyncio
async def test_new_browser_is_backfilled_with_history() -> None:
    hub = Hub()
    await hub.broadcast({"type": "decision", "action": "FORWARD"})
    await hub.broadcast({"type": "status", "msg": "warm"})

    ws = FakeWebSocket()
    await hub.register_browser(ws)
    assert len(ws.sent) == 2  # both prior messages replayed


@pytest.mark.asyncio
async def test_frames_are_not_cached_in_history() -> None:
    hub = Hub()
    await hub.broadcast({"type": "frame", "jpeg_b64": "..."})
    ws = FakeWebSocket()
    await hub.register_browser(ws)
    assert ws.sent == []  # frames go via MJPEG, never the history backfill


@pytest.mark.asyncio
async def test_history_is_bounded() -> None:
    hub = Hub()
    for i in range(_HISTORY_LIMIT + 25):
        await hub.broadcast({"type": "status", "msg": f"s{i}"})
    ws = FakeWebSocket()
    await hub.register_browser(ws)
    assert len(ws.sent) == _HISTORY_LIMIT


@pytest.mark.asyncio
async def test_broadcast_drops_dead_clients() -> None:
    hub = Hub()
    alive, dead = FakeWebSocket(), FakeWebSocket(fail=True)
    await hub.register_browser(alive)
    await hub.register_browser(dead)

    await hub.broadcast({"type": "status", "msg": "ping"})

    assert any("ping" in m for m in alive.sent)
    assert dead not in hub._browser_clients
