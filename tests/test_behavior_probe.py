from __future__ import annotations

from typing import Any

from doomma.probes.behavior import (
    Sample,
    Thresholds,
    evaluate,
    position_span,
    tic_delta,
)


def _thresholds(**overrides: float) -> Thresholds:
    base: dict[str, Any] = {
        "min_tic_delta": 12,
        "min_movement": 10.0,
        "min_decisions": 8,
        "max_shoot_ratio": 0.85,
        "max_noop_ratio": 0.05,
        "min_movement_action_ratio": 0.15,
        "max_parse_fail_ratio": 0.10,
        "min_decision_rate": 0.0,
        "min_reward_gain": 0.0,
    }
    base.update(overrides)
    return Thresholds(**base)


def _samples(
    positions: list[tuple[float, float, float]], tics: list[int]
) -> list[Sample]:
    return [
        Sample(
            t=float(i),
            tic=tic,
            position=pos,
            health=100,
            ammo=50,
            reward=float(i),
            killcount=float(i),
            deathcount=0.0,
        )
        for i, (pos, tic) in enumerate(zip(positions, tics, strict=True))
    ]


def _healthy_samples() -> list[Sample]:
    return _samples(
        positions=[(x, 0.0, 0.0) for x in (0.0, 4.0, 8.0, 12.0, 16.0, 20.0)],
        tics=[0, 6, 12, 18, 24, 30],
    )


def _decisions(actions: list[str], note: str = "") -> list[dict[str, Any]]:
    return [{"action": a, "note": note, "tier": "agent"} for a in actions]


_HEALTHY_ACTIONS = ["FORWARD"] * 5 + ["SHOOT"] * 3 + ["TURN_LEFT"] * 2


def test_position_span_is_bounding_box_diagonal() -> None:
    assert position_span(_samples([(0.0, 0.0, 0.0), (3.0, 4.0, 0.0)], [0, 1])) == 5.0
    assert position_span([]) == 0.0


def test_tic_delta_ignores_episode_resets() -> None:
    # tics 5→10 (+5), 10→2 (reset, ignored), 2→7 (+5) → 10.
    samples = _samples([(0.0, 0.0, 0.0)] * 4, [5, 10, 2, 7])
    assert tic_delta(samples) == 10


def test_healthy_run_passes() -> None:
    report = evaluate(
        _healthy_samples(),
        _decisions(_HEALTHY_ACTIONS),
        duration=10.0,
        interval=1.0,
        thresholds=_thresholds(),
    )
    assert report["ok"] is True
    assert report["failures"] == []
    assert report["tic_delta"] == 30
    assert report["decision_count"] == 10


def test_flags_a_stalled_player() -> None:
    stuck = _samples([(0.0, 0.0, 0.0)] * 6, [0, 6, 12, 18, 24, 30])
    report = evaluate(
        stuck,
        _decisions(_HEALTHY_ACTIONS),
        duration=10.0,
        interval=1.0,
        thresholds=_thresholds(),
    )
    assert report["ok"] is False
    assert any("barely moved" in f for f in report["failures"])


def test_flags_a_frozen_game() -> None:
    frozen = _samples(
        [(x, 0.0, 0.0) for x in (0.0, 4.0, 8.0, 12.0, 16.0, 20.0)], [0] * 6
    )
    report = evaluate(
        frozen,
        _decisions(_HEALTHY_ACTIONS),
        duration=10.0,
        interval=1.0,
        thresholds=_thresholds(),
    )
    assert any("barely advanced" in f for f in report["failures"])


def test_flags_collapse_to_shooting() -> None:
    report = evaluate(
        _healthy_samples(),
        _decisions(["SHOOT"] * 10),
        duration=10.0,
        interval=1.0,
        thresholds=_thresholds(),
    )
    assert report["ok"] is False
    assert any("shoot" in f for f in report["failures"])
    assert any("movement" in f for f in report["failures"])


def test_flags_parse_failure_flood() -> None:
    report = evaluate(
        _healthy_samples(),
        _decisions(_HEALTHY_ACTIONS, note="parse-fail"),
        duration=10.0,
        interval=1.0,
        thresholds=_thresholds(),
    )
    assert report["ok"] is False
    assert any("parse failures" in f for f in report["failures"])
    assert report["parse_fails"] == 10


def test_flags_too_few_samples() -> None:
    report = evaluate(
        _samples([(0.0, 0.0, 0.0), (20.0, 0.0, 0.0)], [0, 30]),
        _decisions(_HEALTHY_ACTIONS),
        duration=10.0,
        interval=1.0,
        thresholds=_thresholds(),
    )
    assert any("too few state samples" in f for f in report["failures"])
