"""Tests for the environment-side action mapping and its contract with the agent.

``actions`` is the dependency-free module from the ``doom_env`` service (added
to the test path in pyproject); ``doomma.action.Action`` is the agent side. The
contract test below is what lets the two services stay in sync without importing
each other across container boundaries.
"""

from __future__ import annotations

import pytest

import actions
from doomma.action import Action


def test_action_names_match_the_agent_action_set() -> None:
    # The single invariant that keeps agent and server speaking the same language.
    assert set(actions.ACTION_NAMES) == {a.value for a in Action}


def test_every_action_is_known() -> None:
    assert all(actions.is_known(a.value) for a in Action)
    assert not actions.is_known("DANCE")


def test_binary_actions_press_one_button() -> None:
    forward = actions.action_vector("FORWARD", 3)
    assert sum(forward) == 1.0
    assert forward[actions.BUTTON_LAYOUT.index("MOVE_FORWARD")] == 1.0

    shoot = actions.action_vector("SHOOT", 14)
    assert shoot[actions.BUTTON_LAYOUT.index("ATTACK")] == 1.0


def test_turning_uses_the_delta_slot_with_per_tic_magnitude() -> None:
    slot = actions.BUTTON_LAYOUT.index("TURN_DELTA")
    left = actions.action_vector("TURN_LEFT", 3)
    right = actions.action_vector("TURN_RIGHT", 3)
    # Net rotation over the tics equals TURN_DEGREES; left is negative (CCW).
    assert left[slot] == -actions.TURN_DEGREES / 3
    assert right[slot] == actions.TURN_DEGREES / 3
    assert left[slot] == -right[slot]


def test_turn_magnitude_guards_against_zero_tics() -> None:
    assert (
        actions.action_vector("TURN_RIGHT", 0)[
            actions.BUTTON_LAYOUT.index("TURN_DELTA")
        ]
        == actions.TURN_DEGREES
    )


@pytest.mark.parametrize("name", ["NOOP", "FLY", "anything-unknown"])
def test_noop_and_unknown_actions_do_nothing(name: str) -> None:
    assert actions.action_vector(name, 3) == [0.0] * len(actions.BUTTON_LAYOUT)
