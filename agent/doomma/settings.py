"""Runtime settings read from the environment.

These are the deployment-time knobs Compose injects (which model, where Ollama
and VizDoom live), kept separate from the gameplay tunables in
``config.yaml``/`AgentConfig`. Parsing them in one typed place means a missing
required variable fails loudly at startup.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

_DEFAULT_VIZDOOM_ENDPOINT = "tcp://vizdoom:5555"
_DEFAULT_DASHBOARD_URL = "http://dashboard:8080"


@dataclass(frozen=True, slots=True)
class Settings:
    """Environment-derived settings for one agent process."""

    model: str
    ollama_url: str
    vizdoom_endpoint: str
    dashboard_url: str
    log_level: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Read settings from ``env`` (defaulting to the process environment).

        ``MODEL`` and ``OLLAMA_HOST`` are required — there is no sensible default
        for which model to run or where to find it.
        """
        env = os.environ if env is None else env
        return cls(
            model=env["MODEL"],
            ollama_url=env["OLLAMA_HOST"],
            vizdoom_endpoint=env.get("VIZDOOM_ENDPOINT", _DEFAULT_VIZDOOM_ENDPOINT),
            dashboard_url=env.get("DASHBOARD_URL", _DEFAULT_DASHBOARD_URL),
            log_level=env.get("LOG_LEVEL", "INFO").upper(),
        )
