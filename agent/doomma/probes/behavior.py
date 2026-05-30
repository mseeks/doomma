"""Behavioural smoke test for a running stack.

Run inside the agent container while the normal agent is also running::

    python -m doomma.probes.behavior --duration 60

The probe *observes* — it never resets or steps the game. It samples VizDoom
state through a second client, tails the agent's JSONL decision log, and exits
non-zero if the agent looks stuck: the game barely advanced, the player barely
moved, decisions stopped, parse failures flooded, or the action stream
collapsed to all-SHOOT/all-NOOP.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import math
import os
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from doomma.action import Action
from doomma.environment import VizDoomClient
from doomma.perception import Hud

_MOVEMENT_ACTIONS = frozenset(
    a.value
    for a in (
        Action.FORWARD,
        Action.BACK,
        Action.TURN_LEFT,
        Action.TURN_RIGHT,
        Action.STRAFE_LEFT,
        Action.STRAFE_RIGHT,
    )
)
_PARSE_FAIL = "parse-fail"


@dataclass(frozen=True, slots=True)
class Sample:
    """One observation of the live game, taken by the probe."""

    t: float
    tic: int
    position: tuple[float, float, float]
    health: int
    ammo: int
    reward: float
    killcount: float
    deathcount: float


@dataclass(frozen=True, slots=True)
class Thresholds:
    """The bounds beyond which the running agent is judged unhealthy."""

    min_tic_delta: int
    min_movement: float
    min_decisions: int
    max_shoot_ratio: float
    max_noop_ratio: float
    min_movement_action_ratio: float
    max_parse_fail_ratio: float
    min_decision_rate: float
    min_reward_gain: float

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Thresholds:
        """Build thresholds from parsed command-line arguments."""
        return cls(
            min_tic_delta=args.min_tic_delta,
            min_movement=args.min_movement,
            min_decisions=args.min_decisions,
            max_shoot_ratio=args.max_shoot_ratio,
            max_noop_ratio=args.max_noop_ratio,
            min_movement_action_ratio=args.min_movement_action_ratio,
            max_parse_fail_ratio=args.max_parse_fail_ratio,
            min_decision_rate=args.min_decision_rate,
            min_reward_gain=args.min_reward_gain,
        )


def position_span(samples: Sequence[Sample]) -> float:
    """The diagonal of the bounding box the player covered, in world units."""
    if len(samples) < 2:
        return 0.0
    xs = [s.position[0] for s in samples]
    ys = [s.position[1] for s in samples]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def tic_delta(samples: Sequence[Sample]) -> int:
    """Total game tics advanced across samples (episodes reset tic to zero)."""
    tics = [s.tic for s in samples]
    return sum(max(0, after - before) for before, after in itertools.pairwise(tics))


def evaluate(
    samples: Sequence[Sample],
    decisions: Sequence[dict[str, Any]],
    *,
    duration: float,
    interval: float,
    thresholds: Thresholds,
) -> dict[str, Any]:
    """Turn raw samples and decisions into a pass/fail report.

    Pure: given the same observations it always produces the same verdict, so
    the health policy can be tested without a running game.
    """
    action_counts = Counter(d.get("action") for d in decisions if d.get("action"))
    total_actions = sum(action_counts.values())
    movement = sum(action_counts[a] for a in _MOVEMENT_ACTIONS)
    shoots = action_counts.get(Action.SHOOT.value, 0)
    noops = action_counts.get(Action.NOOP.value, 0)
    parse_fails = sum(1 for d in decisions if _PARSE_FAIL in str(d.get("note", "")))

    span = position_span(samples)
    tics = tic_delta(samples)
    decision_rate = len(decisions) / max(duration, 0.1)
    parse_fail_ratio = parse_fails / len(decisions) if decisions else 0.0

    kills = deaths = reward = 0.0
    if samples:
        kills = max(0.0, samples[-1].killcount - samples[0].killcount)
        deaths = max(0.0, samples[-1].deathcount - samples[0].deathcount)
        reward = samples[-1].reward - samples[0].reward

    min_samples = max(2, int(duration / max(interval, 0.1)) // 2)
    failures: list[str] = []
    if len(samples) < min_samples:
        failures.append(f"too few state samples: {len(samples)}")
    if tics < thresholds.min_tic_delta:
        failures.append(
            f"game barely advanced: tic_delta={tics} < {thresholds.min_tic_delta}"
        )
    if span < thresholds.min_movement:
        failures.append(
            f"player barely moved: position_span={span:.2f} < {thresholds.min_movement}"
        )
    if len(decisions) < thresholds.min_decisions:
        failures.append(
            f"too few decisions: {len(decisions)} < {thresholds.min_decisions}"
        )
    if total_actions and noops / total_actions > thresholds.max_noop_ratio:
        failures.append(f"too many NOOP actions: {noops}/{total_actions}")
    if total_actions and shoots / total_actions > thresholds.max_shoot_ratio:
        failures.append(f"too many shoot actions: {shoots}/{total_actions}")
    if (
        total_actions
        and movement / total_actions < thresholds.min_movement_action_ratio
    ):
        failures.append(f"too few movement actions: {movement}/{total_actions}")
    if parse_fail_ratio > thresholds.max_parse_fail_ratio:
        failures.append(f"too many parse failures: {parse_fails}/{len(decisions)}")
    if (
        thresholds.min_decision_rate > 0
        and decision_rate < thresholds.min_decision_rate
    ):
        failures.append(
            f"low decision rate: {decision_rate:.2f}/s < {thresholds.min_decision_rate}"
        )
    if thresholds.min_reward_gain > 0 and reward < thresholds.min_reward_gain:
        failures.append(
            f"reward stagnated: gain={reward:.1f} < {thresholds.min_reward_gain}"
        )

    return {
        "ok": not failures,
        "failures": failures,
        "duration_s": duration,
        "sample_count": len(samples),
        "tic_delta": tics,
        "position_span": round(span, 2),
        "first_position": samples[0].position if samples else None,
        "last_position": samples[-1].position if samples else None,
        "decision_count": len(decisions),
        "decision_rate_per_sec": round(decision_rate, 2),
        "tier_counts": dict(Counter(d.get("tier") for d in decisions)),
        "action_counts": dict(action_counts),
        "note_counts": dict(Counter(d.get("note") for d in decisions if d.get("note"))),
        "parse_fails": parse_fails,
        "kills_gained": kills,
        "deaths_gained": deaths,
        "reward_gained": round(reward, 2),
        "latest_sample": asdict(samples[-1]) if samples else None,
    }


def _file_offset(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _read_decisions_since(path: Path, offset: int) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        handle.seek(offset)
        for line in handle:
            try:
                records.append(json.loads(line.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
    return records


async def _await_decisions(path: Path, offset: int, count: int, timeout: float) -> int:
    """Wait until at least ``count`` new decisions land, then return the offset."""
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if len(_read_decisions_since(path, offset)) >= count:
            break
        await asyncio.sleep(1.0)
    return _file_offset(path)


async def probe(args: argparse.Namespace) -> dict[str, Any]:
    """Sample the live game, read the decision log, and evaluate health."""
    log_path = Path(args.log_path)
    start_offset = _file_offset(log_path)
    if args.wait_for_decisions > 0:
        start_offset = await _await_decisions(
            log_path, start_offset, args.wait_for_decisions, args.startup_timeout
        )

    client = VizDoomClient(os.environ.get("VIZDOOM_ENDPOINT", "tcp://vizdoom:5555"))
    samples: list[Sample] = []
    started = time.monotonic()
    try:
        while time.monotonic() - started < args.duration:
            state = await client.get_state()
            hud = Hud.from_variables(
                state.variables, tic=state.tic, total_reward=state.total_reward
            )
            samples.append(
                Sample(
                    t=round(time.monotonic() - started, 3),
                    tic=hud.tic,
                    position=hud.pose.position,
                    health=hud.health,
                    ammo=hud.ammo,
                    reward=hud.total_reward,
                    killcount=float(state.variables.get("KILLCOUNT", 0.0)),
                    deathcount=float(state.variables.get("DEATHCOUNT", 0.0)),
                )
            )
            await asyncio.sleep(args.interval)
    finally:
        await client.close()

    decisions = _read_decisions_since(log_path, start_offset)
    return evaluate(
        samples,
        decisions,
        duration=args.duration,
        interval=args.interval,
        thresholds=Thresholds.from_args(args),
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the behaviour probe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--log-path", default="/app/logs/decisions.jsonl")
    parser.add_argument("--startup-timeout", type=float, default=90.0)
    parser.add_argument("--wait-for-decisions", type=int, default=2)
    parser.add_argument("--min-tic-delta", type=int, default=12)
    parser.add_argument("--min-movement", type=float, default=10.0)
    parser.add_argument("--min-decisions", type=int, default=8)
    parser.add_argument("--max-shoot-ratio", type=float, default=0.85)
    parser.add_argument("--max-noop-ratio", type=float, default=0.05)
    parser.add_argument("--min-movement-action-ratio", type=float, default=0.15)
    parser.add_argument("--max-parse-fail-ratio", type=float, default=0.10)
    parser.add_argument(
        "--min-decision-rate",
        type=float,
        default=0.0,
        help="Minimum decisions per second; 0 disables the check.",
    )
    parser.add_argument(
        "--min-reward-gain",
        type=float,
        default=0.0,
        help="Minimum total_reward delta over the probe duration.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the probe and print its JSON report; exit non-zero on failure."""
    report = asyncio.run(probe(parse_args()))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
