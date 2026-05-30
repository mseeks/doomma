"""The inputs to and the outcome of one decision.

`DecisionContext` is everything the model is shown for a single tick;
`Decision` is what came back. Both are immutable value objects — the context
knows how to render its own prompt, and the decision knows how to render its own
telemetry record, so the surrounding services stay thin.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from doomma.action import Action
from doomma.perception import Frame, Hud

# Surfaced on the record when the model output couldn't be parsed into an
# action; the dashboard and behaviour probe key on this exact string.
PARSE_FAILURE_NOTE = "parse-fail"


def _clip(text: str, limit: int) -> str:
    """Cap ``text`` at ``limit`` characters, marking truncation with an ellipsis."""
    return text if len(text) <= limit else text[:limit] + "…"


@dataclass(frozen=True, slots=True)
class DecisionContext:
    """Everything the model needs to decide one action."""

    # Recent frames, OLDEST→NEWEST (the last is the current view). The sequence
    # lets the model perceive motion from the pixels alone.
    frames: tuple[Frame, ...]
    hud: Hud
    # Human-readable trail of recent actions, paired with the frame sequence so
    # the model can correlate an action with how the view changed.
    memory: str = ""

    def to_prompt(self) -> str:
        """Render the compact JSON prompt that accompanies the frames.

        The images are the model's real source of truth; this object just adds
        how many views are attached, the HUD numbers, and the recent-action
        trail. Keys are emitted only when they carry information.
        """
        body: dict[str, Any] = {
            "views": len(self.frames),
            "hud": self.hud.to_prompt_dict(),
        }
        if self.memory:
            body["recent_actions"] = self.memory
        return json.dumps(body, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class Decision:
    """The action the model chose for one tick, plus how it got there."""

    model: str
    # Always a valid action: the parsed move, or the configured fallback when
    # the model output could not be parsed (see ``note``).
    action: Action
    latency_ms: float
    input_tokens: int
    output_tokens: int
    raw_output: str
    note: str = ""
    thinking: str = ""

    def to_record(self, *, raw_max: int = 512) -> dict[str, Any]:
        """Render the telemetry/JSONL record for the dashboard and probes.

        Thinking gets a larger budget than ``raw_output``: the boilerplate
        preamble the dashboard strips eats into it, so we keep enough of the
        substantive spatial reasoning to fill the reel's stream.
        """
        return {
            # The dashboard and probes still key on a "tier" field; the tiered
            # stack is gone, so there is only ever one.
            "tier": "agent",
            "model": self.model,
            "action": self.action.value,
            "latency_ms": self.latency_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "raw_output": _clip(self.raw_output, raw_max),
            "note": self.note,
            "thinking": _clip(self.thinking, max(raw_max, 1400)),
        }
