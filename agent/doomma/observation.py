"""The environment's reply, parsed into a typed snapshot.

The VizDoom server speaks msgpack dicts; `GameState.from_reply` is the single
place that untyped wire data crosses into the typed domain (parse, don't
validate). Everything downstream works with a `GameState`, never a raw dict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from doomma.perception import Frame


@dataclass(frozen=True, slots=True)
class GameState:
    """A single observation from the environment."""

    frame: Frame | None
    variables: Mapping[str, float] = field(default_factory=dict)
    tic: int = 0
    total_reward: float = 0.0
    # The episode is over (the agent died or the level ended); the game loop
    # resets on the next iteration. The server signals this as either
    # ``terminal`` (no live state to read) or ``done`` (the step that ended it).
    terminal: bool = False

    @classmethod
    def from_reply(cls, reply: Mapping[str, Any]) -> GameState:
        """Parse a VizDoom server reply into a `GameState`."""
        frame_jpeg = reply.get("frame_jpeg")
        return cls(
            frame=Frame(frame_jpeg) if frame_jpeg else None,
            variables=reply.get("variables") or {},
            tic=int(reply.get("tic", 0)),
            total_reward=float(reply.get("total_reward", 0.0)),
            terminal=bool(reply.get("terminal") or reply.get("done")),
        )
