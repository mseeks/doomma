"""The action space, as pure data — no VizDoom dependency.

This is the environment side of the agent/server contract: the action *names*
here must match ``doomma.action.Action`` exactly (a test asserts it), and the
button *layout* is the single source of truth ``server.py`` builds its
``vizdoom`` button list from. Keeping it import-free means the mapping can be
unit-tested without installing VizDoom.

This is the canonical single-button set: most actions press one binary button;
turning is a single DELTA button so one "turn" rotates the view by a fixed,
linear amount instead of riding Doom's key-hold acceleration ramp (which made an
isolated TURN barely move and sustained turns overshoot).
"""

from __future__ import annotations

# Canonical action names. MUST equal the set of ``doomma.action.Action`` values
# — if you add an action, add it on both sides or the agent presses the wrong
# button silently (a contract test guards this).
ACTION_NAMES: tuple[str, ...] = (
    "NOOP",
    "FORWARD",
    "BACK",
    "TURN_LEFT",
    "TURN_RIGHT",
    "STRAFE_LEFT",
    "STRAFE_RIGHT",
    "SHOOT",
    "USE",
)

# The button layout as abstract roles. ``server.py`` maps each role to a
# ``vizdoom.Button`` in this exact order, so the slot indices below stay valid.
BUTTON_LAYOUT: tuple[str, ...] = (
    "ATTACK",
    "USE",
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "TURN_DELTA",
    "MOVE_LEFT",
    "MOVE_RIGHT",
)

# Each binary action presses exactly one button role.
_BINARY_BUTTON: dict[str, str] = {
    "SHOOT": "ATTACK",
    "USE": "USE",
    "FORWARD": "MOVE_FORWARD",
    "BACK": "MOVE_BACKWARD",
    "STRAFE_LEFT": "MOVE_LEFT",
    "STRAFE_RIGHT": "MOVE_RIGHT",
}
_SLOT: dict[str, int] = {role: index for index, role in enumerate(BUTTON_LAYOUT)}

# Net view rotation (degrees) produced by ONE turn decision. Small enough to
# fine-tune aim, large enough to close on a target in a few steps. The model
# decides when and how often to turn; this only sets the step size.
TURN_DEGREES: float = 12.0

# Tics ATTACK is held for one SHOOT. A trigger pull must outlast the weapon's
# fire/refire cycle or it produces no bullet — at small tic_skip most shots were
# swallowed mid-cooldown. This guarantees one discharge per SHOOT decision
# without auto-firing on the model's behalf.
SHOOT_TICS: int = 14


def is_known(name: str) -> bool:
    """Whether ``name`` is a recognized action."""
    return name in ACTION_NAMES


def action_vector(
    name: str, tics: int, *, turn_degrees: float = TURN_DEGREES
) -> list[float]:
    """Return the per-button vector for ``name`` over ``tics`` tics.

    Binary buttons are 0/1. Turning sets the DELTA slot to a per-tic value so the
    net rotation over ``tics`` tics equals ``turn_degrees`` (the sign picks the
    direction). NOOP and any unrecognized name produce the all-zero (do-nothing)
    vector.
    """
    vector = [0.0] * len(BUTTON_LAYOUT)
    if name in _BINARY_BUTTON:
        vector[_SLOT[_BINARY_BUTTON[name]]] = 1.0
    elif name == "TURN_LEFT":  # turning left increases the view ANGLE (CCW)
        vector[_SLOT["TURN_DELTA"]] = -turn_degrees / max(tics, 1)
    elif name == "TURN_RIGHT":
        vector[_SLOT["TURN_DELTA"]] = turn_degrees / max(tics, 1)
    return vector
