from __future__ import annotations

import pytest

from doomma.settings import Settings


def test_reads_required_and_default_settings() -> None:
    settings = Settings.from_env(
        {"MODEL": "gemma3:12b", "OLLAMA_HOST": "http://host:11434"}
    )
    assert settings.model == "gemma3:12b"
    assert settings.ollama_url == "http://host:11434"
    assert settings.vizdoom_endpoint == "tcp://vizdoom:5555"
    assert settings.dashboard_url == "http://dashboard:8080"
    assert settings.log_level == "INFO"


def test_overrides_and_uppercases_log_level() -> None:
    settings = Settings.from_env(
        {
            "MODEL": "m",
            "OLLAMA_HOST": "h",
            "VIZDOOM_ENDPOINT": "tcp://x:1",
            "DASHBOARD_URL": "http://y:2",
            "LOG_LEVEL": "debug",
        }
    )
    assert settings.vizdoom_endpoint == "tcp://x:1"
    assert settings.dashboard_url == "http://y:2"
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize("missing", ["MODEL", "OLLAMA_HOST"])
def test_required_settings_raise_when_absent(missing: str) -> None:
    env = {"MODEL": "m", "OLLAMA_HOST": "h"}
    del env[missing]
    with pytest.raises(KeyError):
        Settings.from_env(env)
