"""Typed agent configuration, parsed once from ``config.yaml``.

The YAML is read at startup and turned into an immutable `AgentConfig` here, so
the rest of the package navigates ``config.sampling.temperature`` rather than
indexing untyped dicts. A malformed config fails fast, at parse time, with a
clear message — not three modules later with a ``KeyError``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from doomma.action import Action


@dataclass(frozen=True, slots=True)
class SamplingPolicy:
    """How the model is sampled for each decision.

    With ``think`` on, ``num_predict`` must hold the reasoning trace *plus* the
    final action word, so it is generous — it is a ceiling, not a target (short
    decisions stop early). See AGENTS.md §2.5.
    """

    temperature: float
    num_predict: int
    think: bool


@dataclass(frozen=True, slots=True)
class VisionConfig:
    """Multi-frame vision: how many recent frames the model sees per tick."""

    frames: int


@dataclass(frozen=True, slots=True)
class MemoryConfig:
    """Short-term memory fed back to the model."""

    recent_actions: int


@dataclass(frozen=True, slots=True)
class TelemetryConfig:
    """Where decisions are logged and how much raw output to keep."""

    raw_output_max_bytes: int
    jsonl_path: str | None


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """The full set of tunables the agent loads at startup."""

    sampling: SamplingPolicy
    vision: VisionConfig
    memory: MemoryConfig
    telemetry: TelemetryConfig
    image_tokens: int
    tic_skip: int
    # Executed when the model output can't be parsed into a valid action.
    fallback_action: Action

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> AgentConfig:
        """Parse a loaded-YAML mapping into a validated `AgentConfig`."""
        sampling = raw["sampling"]
        telemetry = raw["telemetry"]
        vision = raw.get("vision") or {}
        memory = raw.get("memory") or {}

        fallback_name = raw.get("fallback_action", Action.NOOP.value)
        fallback = Action.parse(str(fallback_name))
        if fallback is None:
            raise ValueError(f"fallback_action {fallback_name!r} is not a known action")

        return cls(
            sampling=SamplingPolicy(
                temperature=float(sampling["temperature"]),
                num_predict=int(sampling["num_predict"]),
                think=bool(sampling.get("think", False)),
            ),
            # At least one frame must be sent each tick, whatever the config says.
            vision=VisionConfig(frames=max(1, int(vision.get("frames", 3)))),
            memory=MemoryConfig(recent_actions=int(memory.get("recent_actions", 8))),
            telemetry=TelemetryConfig(
                raw_output_max_bytes=int(telemetry["raw_output_max_bytes"]),
                jsonl_path=telemetry.get("jsonl_path"),
            ),
            image_tokens=int(raw["image_tokens"]),
            tic_skip=int(raw.get("tic_skip", 3)),
            fallback_action=fallback,
        )
