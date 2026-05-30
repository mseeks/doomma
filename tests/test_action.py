from __future__ import annotations

import pytest

from doomma.action import Action


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("FORWARD", Action.FORWARD),
        ("forward", Action.FORWARD),  # case-insensitive
        ("  SHOOT  ", Action.SHOOT),  # surrounding whitespace
        ("shoot.", Action.SHOOT),  # trailing punctuation
        ('"USE"', Action.USE),  # wrapping quotes
        ("TURN_LEFT!", Action.TURN_LEFT),
        ("STRAFE_RIGHT", Action.STRAFE_RIGHT),
    ],
)
def test_parses_whole_word_answer(raw: str, expected: Action) -> None:
    assert Action.parse(raw) == expected


def test_scans_for_action_inside_prose() -> None:
    assert (
        Action.parse("The monster is on the left, so I will TURN_LEFT now.")
        == Action.TURN_LEFT
    )


def test_scans_past_a_reasoning_block() -> None:
    reply = "<think>enemy drifting center, line up the shot</think>\nSHOOT"
    assert Action.parse(reply) == Action.SHOOT


def test_returns_first_recognized_token() -> None:
    assert Action.parse("maybe FORWARD or maybe BACK") == Action.FORWARD


@pytest.mark.parametrize("raw", ["", "   ", "the sky is blue", "FORWARDS", "LEFT"])
def test_returns_none_when_unparseable(raw: str) -> None:
    assert Action.parse(raw) is None


def test_substring_does_not_falsely_match() -> None:
    # "FORWARDS" contains "FORWARD" but is a different whole word.
    assert Action.parse("FORWARDS") is None


def test_action_is_its_own_string_value() -> None:
    # StrEnum members are interchangeable with their string value, which the
    # wire/telemetry layers rely on.
    assert Action.FORWARD == "FORWARD"
    assert Action.FORWARD.value == "FORWARD"
