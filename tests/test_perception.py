from __future__ import annotations

from doomma.perception import Hud, Pose


def test_from_variables_reads_the_hud_numbers() -> None:
    hud = Hud.from_variables(
        {
            "HEALTH": 87.0,
            "ARMOR": 25.0,
            "SELECTED_WEAPON": 3.0,
            "SELECTED_WEAPON_AMMO": 42.0,
        },
        tic=10,
        total_reward=4.5,
    )
    assert (hud.health, hud.armor, hud.weapon, hud.ammo) == (87, 25, 3, 42)
    assert hud.tic == 10
    assert hud.total_reward == 4.5


def test_ammo_falls_back_through_alternate_variable_names() -> None:
    # The selected-weapon counter wins when present...
    primary = Hud.from_variables(
        {"SELECTED_WEAPON_AMMO": 12.0, "AMMO2": 99.0}, tic=0, total_reward=0.0
    )
    assert primary.ammo == 12
    # ...otherwise the first fixed slot that exists is used.
    fallback = Hud.from_variables({"AMMO3": 7.0}, tic=0, total_reward=0.0)
    assert fallback.ammo == 7


def test_missing_variables_default_to_zero() -> None:
    hud = Hud.from_variables({}, tic=0, total_reward=0.0)
    assert (hud.health, hud.armor, hud.weapon, hud.ammo) == (0, 0, 0, 0)
    assert hud.pose == Pose(0.0, 0.0, 0.0, 0.0)


def test_pose_captures_position_and_angle() -> None:
    hud = Hud.from_variables(
        {
            "POSITION_X": 1.5,
            "POSITION_Y": -2.5,
            "POSITION_Z": 3.0,
            "ANGLE": 270.0,
        },
        tic=0,
        total_reward=0.0,
    )
    assert hud.pose == Pose(1.5, -2.5, 3.0, 270.0)
    assert hud.pose.position == (1.5, -2.5, 3.0)


def test_to_prompt_dict_exposes_only_status_numbers(hud: Hud) -> None:
    # Pose/tic/reward are telemetry-only and must not reach the model.
    assert hud.to_prompt_dict() == {"health": 80, "armor": 10, "weapon": 2, "ammo": 30}
