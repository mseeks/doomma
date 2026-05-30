from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from doomma.action import Action
from doomma.config import AgentConfig

_MINIMAL = {
    "sampling": {"temperature": 0.3, "num_predict": 2048, "think": True},
    "image_tokens": 256,
    "telemetry": {"raw_output_max_bytes": 512},
}


def test_parses_a_full_config() -> None:
    config = AgentConfig.from_mapping(
        {
            "sampling": {"temperature": 0.5, "num_predict": 16, "think": False},
            "image_tokens": 128,
            "tic_skip": 5,
            "vision": {"frames": 2},
            "memory": {"recent_actions": 4},
            "telemetry": {"raw_output_max_bytes": 256, "jsonl_path": "/tmp/d.jsonl"},
            "fallback_action": "FORWARD",
        }
    )
    assert config.sampling == config.sampling.__class__(0.5, 16, False)
    assert config.image_tokens == 128
    assert config.tic_skip == 5
    assert config.vision.frames == 2
    assert config.memory.recent_actions == 4
    assert config.telemetry.jsonl_path == "/tmp/d.jsonl"
    assert config.fallback_action is Action.FORWARD


def test_applies_documented_defaults() -> None:
    config = AgentConfig.from_mapping(_MINIMAL)
    assert config.tic_skip == 3
    assert config.vision.frames == 3
    assert config.memory.recent_actions == 8
    assert config.fallback_action is Action.NOOP
    assert config.telemetry.jsonl_path is None


def test_vision_frames_clamped_to_at_least_one() -> None:
    config = AgentConfig.from_mapping({**_MINIMAL, "vision": {"frames": 0}})
    assert config.vision.frames == 1


@pytest.mark.parametrize("missing", ["sampling", "image_tokens", "telemetry"])
def test_required_keys_raise(missing: str) -> None:
    raw = {k: v for k, v in _MINIMAL.items() if k != missing}
    with pytest.raises(KeyError):
        AgentConfig.from_mapping(raw)


def test_unknown_fallback_action_is_rejected() -> None:
    with pytest.raises(ValueError, match="fallback_action"):
        AgentConfig.from_mapping({**_MINIMAL, "fallback_action": "DANCE"})


def test_parses_the_shipped_config_yaml() -> None:
    # The real config.yaml must always load — it is the production default.
    raw = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "agent" / "config.yaml").read_text()
    )
    config = AgentConfig.from_mapping(raw)
    assert config.sampling.think is True
    assert config.image_tokens > 0
    assert config.fallback_action is Action.NOOP
