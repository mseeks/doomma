"""What the agent reads off the screen and the status bar.

The agent relies on the model's own vision for everything spatial — enemies,
walls, doors, pickups, aim — directly from the game frame. The only thing we
lift out of VizDoom is the `Hud`: the numbers a player reads off the status bar
(health, armor, weapon, ammo) that aren't legible in a 320x240 JPEG.

`Pose` is captured too, but only for telemetry and as a hook for future spatial
memory; it is deliberately *not* fed to the model as navigation guidance —
orienting in the level is the model's job (see AGENTS.md §2.4).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NewType

# A single JPEG-encoded game frame. The distinct type keeps raw frame bytes from
# being confused with the base64 strings the telemetry/HTTP layers traffic in.
Frame = NewType("Frame", bytes)


def _first_present(
    variables: Mapping[str, float], *names: str, default: float = 0.0
) -> float:
    """Return the first variable that is present, falling back to ``default``.

    Scenarios expose ammo under different names (the selected weapon's counter,
    or a fixed slot like ``AMMO2``), so callers pass an ordered preference list.
    """
    return next((variables[name] for name in names if name in variables), default)


@dataclass(frozen=True, slots=True)
class Pose:
    """The player's location and facing in world space (telemetry only)."""

    x: float
    y: float
    z: float
    angle_deg: float

    @property
    def position(self) -> tuple[float, float, float]:
        """The (x, y, z) world coordinate, for movement-distance metrics."""
        return (self.x, self.y, self.z)


@dataclass(frozen=True, slots=True)
class Hud:
    """The status-bar numbers for one tick. The frame carries everything else."""

    health: int
    armor: int
    weapon: int
    ammo: int
    pose: Pose
    tic: int
    total_reward: float

    @classmethod
    def from_variables(
        cls,
        variables: Mapping[str, float],
        *,
        tic: int,
        total_reward: float,
    ) -> Hud:
        """Build a `Hud` from a VizDoom game-variable map."""
        return cls(
            health=int(_first_present(variables, "HEALTH")),
            armor=int(_first_present(variables, "ARMOR")),
            weapon=int(_first_present(variables, "SELECTED_WEAPON")),
            ammo=int(
                _first_present(variables, "SELECTED_WEAPON_AMMO", "AMMO2", "AMMO3")
            ),
            pose=Pose(
                x=_first_present(variables, "POSITION_X"),
                y=_first_present(variables, "POSITION_Y"),
                z=_first_present(variables, "POSITION_Z"),
                angle_deg=_first_present(variables, "ANGLE"),
            ),
            tic=tic,
            total_reward=total_reward,
        )

    def to_prompt_dict(self) -> dict[str, int]:
        """The compact HUD the model sees alongside the frame sequence."""
        return {
            "health": self.health,
            "armor": self.armor,
            "weapon": self.weapon,
            "ammo": self.ammo,
        }
