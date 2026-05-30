"""VizDoom ZMQ REQ/REP server.

Wraps a single VizDoom game and exposes it to the agent over ZMQ + msgpack.
Designed for synchronous play: the agent issues ``reset`` / ``step`` /
``get_state`` and the game advances only in response, so the agent dictates the
clock (AGENTS.md §2.2).

Wire protocol — every request is a msgpack dict::

    {"op": "reset"}
    {"op": "step", "action": "FORWARD", "tics": 4}
    {"op": "get_state"}
    {"op": "buttons"}  # the supported action names
    {"op": "ping"}

Every reply is a msgpack dict, either ``{"ok": true, ...}`` or
``{"ok": false, "error": "..."}``. Frames are raw JPEG bytes under
``frame_jpeg`` to keep payloads compact on the wire.
"""

from __future__ import annotations

import io
import logging
import os
import signal
import sys
from pathlib import Path
from types import FrameType
from typing import Any

import msgpack
import numpy as np
import vizdoom as vzd
import zmq
from PIL import Image

from actions import ACTION_NAMES, BUTTON_LAYOUT, SHOOT_TICS, action_vector, is_known

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s vizdoom %(message)s",
)
log = logging.getLogger("vizdoom-server")

SCENARIO = os.environ.get("SCENARIO", "basic.cfg")
BIND = os.environ.get("BIND", "tcp://0.0.0.0:5555")

_DEFAULT_STEP_TICS = 4
_JPEG_QUALITY = 70
# A full Freedoom level never ends on its own; cap the episode so a stuck agent
# eventually restarts instead of staring at a wall forever (~120 s at 35 tics/s).
_FULL_GAME_TIMEOUT_TICS = 4200

# Each abstract button role (from ``actions.BUTTON_LAYOUT``) mapped to a VizDoom
# button, in that exact order — this is the only place engine buttons appear.
_ROLE_TO_BUTTON: dict[str, vzd.Button] = {
    "ATTACK": vzd.Button.ATTACK,
    "USE": vzd.Button.USE,
    "MOVE_FORWARD": vzd.Button.MOVE_FORWARD,
    "MOVE_BACKWARD": vzd.Button.MOVE_BACKWARD,
    "TURN_DELTA": vzd.Button.TURN_LEFT_RIGHT_DELTA,
    "MOVE_LEFT": vzd.Button.MOVE_LEFT,
    "MOVE_RIGHT": vzd.Button.MOVE_RIGHT,
}
BUTTONS: list[vzd.Button] = [_ROLE_TO_BUTTON[role] for role in BUTTON_LAYOUT]

# Exposed for telemetry/perception; the agent reads the scene from the frame.
_EXTRA_VARIABLES: list[vzd.GameVariable] = [
    vzd.GameVariable.HEALTH,
    vzd.GameVariable.ARMOR,
    vzd.GameVariable.SELECTED_WEAPON,
    vzd.GameVariable.SELECTED_WEAPON_AMMO,
    vzd.GameVariable.POSITION_X,
    vzd.GameVariable.POSITION_Y,
    vzd.GameVariable.POSITION_Z,
    vzd.GameVariable.ANGLE,
    vzd.GameVariable.KILLCOUNT,
    vzd.GameVariable.DEATHCOUNT,
]


def _encode_jpeg(frame: np.ndarray, quality: int = _JPEG_QUALITY) -> bytes:
    """Encode an HxWx3 RGB uint8 frame as JPEG bytes."""
    buffer = io.BytesIO()
    Image.fromarray(frame, mode="RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _build_game() -> vzd.DoomGame:
    """Create and configure the underlying VizDoom game."""
    game = vzd.DoomGame()

    if SCENARIO in ("full_game", "full_game.cfg"):
        # Not a bundled scenario .cfg — play the actual Freedoom levels from the
        # IWAD that ships with the pip package, starting on MAP01. Every setting
        # we care about is forced below, so we skip load_config for this mode.
        iwad = Path(vzd.__file__).resolve().parent / "freedoom2.wad"
        if not iwad.exists():
            raise FileNotFoundError(f"freedoom2.wad not found at {iwad}")
        log.info("Loading full game from IWAD %s (map01)", iwad)
        game.set_doom_game_path(str(iwad))
        game.set_doom_map("map01")
        game.set_episode_timeout(_FULL_GAME_TIMEOUT_TICS)
    else:
        # Load the scenario config, then override the settings we always want.
        # Prefer a scenario under /app/scenarios, else the pip-bundled ones.
        candidates = [
            Path("/app/scenarios") / SCENARIO,
            Path(vzd.scenarios_path) / SCENARIO,
        ]
        cfg_path = next((p for p in candidates if p.exists()), None)
        if cfg_path is None:
            tried = ", ".join(str(p) for p in candidates)
            raise FileNotFoundError(f"Scenario {SCENARIO!r} not found. Tried: {tried}")
        log.info("Loading scenario %s", cfg_path)
        game.load_config(str(cfg_path))

    game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    game.set_screen_format(vzd.ScreenFormat.RGB24)

    # The agent reasons from the screen buffer alone; the ground-truth
    # labels/depth/automap buffers stay off — we build no symbolic perception.
    game.set_labels_buffer_enabled(False)
    game.set_depth_buffer_enabled(False)
    game.set_automap_buffer_enabled(False)

    game.set_window_visible(False)
    game.set_sound_enabled(False)
    game.set_mode(vzd.Mode.PLAYER)  # synchronous; the agent dictates the clock

    # Replace whatever buttons the scenario configured with our canonical set so
    # the action space stays stable across scenarios.
    game.set_available_buttons(BUTTONS)

    # Additively expose the HUD/telemetry variables (set_* is additive).
    existing = set(game.get_available_game_variables())
    game.set_available_game_variables(
        list(game.get_available_game_variables())
        + [v for v in _EXTRA_VARIABLES if v not in existing]
    )

    game.init()
    return game


def _state_to_payload(game: vzd.DoomGame, frame_jpeg: bytes | None) -> dict[str, Any]:
    """Serialize the current game state into a msgpack-friendly dict."""
    state = game.get_state()
    if state is None:
        return {
            "ok": True,
            "terminal": True,
            "frame_jpeg": frame_jpeg,
            "total_reward": game.get_total_reward(),
        }
    variables = {
        name.name: float(state.game_variables[i])
        for i, name in enumerate(game.get_available_game_variables())
    }
    return {
        "ok": True,
        "terminal": False,
        "frame_jpeg": frame_jpeg,
        "tic": int(state.tic),
        "variables": variables,
        "total_reward": game.get_total_reward(),
    }


def _current_frame(game: vzd.DoomGame) -> bytes | None:
    state = game.get_state()
    if state is None or state.screen_buffer is None:
        return None
    return _encode_jpeg(state.screen_buffer)


class Server:
    """A tiny request/reply dispatcher around a `DoomGame`."""

    def __init__(self) -> None:
        self.game = _build_game()
        self.game.new_episode()
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.REP)
        self.sock.bind(BIND)
        log.info("VizDoom server listening on %s", BIND)

    def close(self) -> None:
        """Tear down the socket, ZMQ context, and game."""
        try:
            self.sock.close(linger=0)
        finally:
            self.ctx.term()
        try:
            self.game.close()
        except Exception:  # pragma: no cover - best effort on shutdown
            log.exception("error closing game")

    def _handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        if op == "ping":
            return {"ok": True, "pong": True}
        if op == "buttons":
            return {"ok": True, "actions": list(ACTION_NAMES)}
        if op == "reset":
            self.game.new_episode()
            return _state_to_payload(self.game, _current_frame(self.game))
        if op == "get_state":
            return _state_to_payload(self.game, _current_frame(self.game))
        if op == "step":
            action = str(request.get("action", "NOOP"))
            tics = int(request.get("tics", _DEFAULT_STEP_TICS))
            return self._step(action, tics)
        return {"ok": False, "error": f"unknown op: {op!r}"}

    def _step(self, action: str, tics: int) -> dict[str, Any]:
        tics = max(tics, 1)
        # A SHOOT must hold the trigger long enough to actually discharge; the
        # requested tic_skip is too short to outlast the fire cycle.
        if action == "SHOOT":
            tics = max(tics, SHOOT_TICS)
        if not is_known(action):
            log.warning("Unknown action %r, falling back to NOOP", action)

        reward = self.game.make_action(action_vector(action, tics), tics)
        done = self.game.is_episode_finished()
        payload = _state_to_payload(self.game, _current_frame(self.game))
        payload["reward"] = float(reward)
        payload["done"] = bool(done)
        if done:
            payload["terminal"] = True
        return payload

    def serve_forever(self) -> None:
        """Block, handling one request/reply pair at a time."""
        while True:
            raw = self.sock.recv()
            try:
                request = msgpack.unpackb(raw, raw=False)
                if not isinstance(request, dict):
                    raise TypeError("request must be a dict")
                reply = self._handle(request)
            except Exception as exc:  # pragma: no cover - defensive
                log.exception("request handling failed")
                reply = {"ok": False, "error": str(exc)}
            self.sock.send(msgpack.packb(reply, use_bin_type=True))


def main() -> int:
    """Run the server until a termination signal arrives."""
    server = Server()

    def _shutdown(signum: int, _frame: FrameType | None) -> None:
        log.info("Received signal %s, shutting down", signum)
        server.close()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        server.serve_forever()
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
