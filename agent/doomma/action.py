"""The agent's vocabulary of moves.

`Action` is the single source of truth for what the agent can do. Its members,
in declaration order, are the canonical action set; the VizDoom server maps the
same names to engine buttons (a contract test keeps the two in sync). Because
`Action` is the only legal currency the rest of the package trades in, mypy
guarantees the game can never be handed a move that does not exist — the check
the old code performed at runtime is now a property of the type.

This is the canonical Doom button set: exactly one button (or none) per action.
There are no combined move-and-shoot actions and no router-only pseudo-actions —
the model picks one of these every tick by looking at the frame.
"""

from __future__ import annotations

import re
from enum import StrEnum

# Model replies are forced uppercase before scanning, so the token alphabet is
# just uppercase letters and the underscore that joins compound names.
_ACTION_TOKEN = re.compile(r"[A-Z_]+")

# Trailing punctuation a model tends to append to a one-word answer.
_PUNCTUATION = ".,!?\"'`"


class Action(StrEnum):
    """A discrete move the agent can execute for one decision."""

    NOOP = "NOOP"
    FORWARD = "FORWARD"
    BACK = "BACK"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    STRAFE_LEFT = "STRAFE_LEFT"
    STRAFE_RIGHT = "STRAFE_RIGHT"
    SHOOT = "SHOOT"
    USE = "USE"

    @classmethod
    def parse(cls, response: str) -> Action | None:
        """Extract the first recognized action from a model response.

        The model is asked for a single uppercase word, but reasoning models
        wrap the answer in a sentence (or a whole `<think>` trace). We accept
        the reply verbatim if it is the action modulo surrounding punctuation,
        otherwise scan left-to-right for the first word that names an action.

        Returns:
            The matched `Action`, or `None` when nothing recognizable is found
            (the caller substitutes its fallback and records a parse failure).
        """
        if not response:
            return None

        upper = response.upper()
        whole_word = upper.strip().strip(_PUNCTUATION)
        if (action := cls.__members__.get(whole_word)) is not None:
            return action

        for token in _ACTION_TOKEN.findall(upper):
            if (action := cls.__members__.get(token)) is not None:
                return action
        return None
