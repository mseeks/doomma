from __future__ import annotations

import json

from doomma.action import Action
from doomma.decision import PARSE_FAILURE_NOTE, Decision, DecisionContext
from doomma.perception import Frame, Hud


def _decision(**overrides: object) -> Decision:
    base = {
        "model": "gemma",
        "action": Action.FORWARD,
        "latency_ms": 12.0,
        "input_tokens": 100,
        "output_tokens": 7,
        "raw_output": "FORWARD",
        "note": "",
        "thinking": "",
    }
    base.update(overrides)
    return Decision(**base)  # type: ignore[arg-type]


def test_to_prompt_includes_view_count_and_hud(hud: Hud) -> None:
    ctx = DecisionContext(frames=(Frame(b"a"), Frame(b"b")), hud=hud)
    body = json.loads(ctx.to_prompt())
    assert body["views"] == 2
    assert body["hud"] == {"health": 80, "armor": 10, "weapon": 2, "ammo": 30}
    # Memory is omitted when empty so the prompt prefix stays stable.
    assert "recent_actions" not in body


def test_to_prompt_includes_memory_when_present(hud: Hud) -> None:
    ctx = DecisionContext(frames=(Frame(b"a"),), hud=hud, memory="FORWARD → SHOOT")
    assert json.loads(ctx.to_prompt())["recent_actions"] == "FORWARD → SHOOT"


def test_to_prompt_is_compact(hud: Hud) -> None:
    ctx = DecisionContext(frames=(Frame(b"a"),), hud=hud)
    assert ", " not in ctx.to_prompt()  # separators are tight


def test_record_carries_legacy_tier_and_action_value() -> None:
    record = _decision(action=Action.NOOP).to_record()
    assert record["tier"] == "agent"
    assert record["action"] == "NOOP"


def test_record_truncates_raw_output_with_ellipsis() -> None:
    record = _decision(raw_output="x" * 100).to_record(raw_max=10)
    assert record["raw_output"] == "x" * 10 + "…"


def test_record_keeps_short_output_untouched() -> None:
    record = _decision(raw_output="SHOOT").to_record(raw_max=512)
    assert record["raw_output"] == "SHOOT"


def test_record_gives_thinking_a_larger_budget_than_raw_output() -> None:
    # Thinking gets max(raw_max, 1400); with a small raw_max the floor wins.
    record = _decision(thinking="t" * 1500).to_record(raw_max=10)
    assert record["thinking"] == "t" * 1400 + "…"


def test_record_surfaces_the_parse_failure_note() -> None:
    record = _decision(note=PARSE_FAILURE_NOTE).to_record()
    assert record["note"] == PARSE_FAILURE_NOTE
