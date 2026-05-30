"""Composition root: load config, wire the adapters, run the loop.

This is the only module that knows about every concrete adapter at once. It
reads the gameplay config and runtime settings, warms the model, assembles the
`GameLoop` from its ports, and handles SIGINT/SIGTERM for a clean
``docker compose`` shutdown.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys
from pathlib import Path

import yaml

from doomma.config import AgentConfig
from doomma.decider import Decider
from doomma.environment import VizDoomClient
from doomma.loop import GameLoop
from doomma.ollama import OllamaClient
from doomma.settings import Settings
from doomma.telemetry import Telemetry, telemetry_ws_url

log = logging.getLogger("doomma")

# config.yaml and prompts/ live at the working dir (/app); the package sits one
# level down at /app/doomma. Both are overridable for local runs and tests.
_APP_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH = Path(os.environ.get("CONFIG_PATH", _APP_ROOT / "config.yaml"))
_PROMPTS_DIR = Path(os.environ.get("PROMPTS_DIR", _APP_ROOT / "prompts"))

_ENV_READY_RETRIES = 30
_ENV_READY_DELAY_S = 1.0


def _load_config() -> AgentConfig:
    with _CONFIG_PATH.open(encoding="utf-8") as handle:
        return AgentConfig.from_mapping(yaml.safe_load(handle))


async def _await_environment(environment: VizDoomClient) -> None:
    """Block until the VizDoom server answers a ping, or give up."""
    for attempt in range(1, _ENV_READY_RETRIES + 1):
        if await environment.ping():
            log.info("vizdoom reachable")
            return
        log.info("waiting for vizdoom (%d/%d)…", attempt, _ENV_READY_RETRIES)
        await asyncio.sleep(_ENV_READY_DELAY_S)
    raise RuntimeError("vizdoom server never came up")


async def _run() -> int:
    config = _load_config()
    settings = Settings.from_env()
    log.info("model: %s", settings.model)

    model = OllamaClient(settings.ollama_url)
    environment = VizDoomClient(settings.vizdoom_endpoint)
    telemetry = Telemetry(
        ws_url=telemetry_ws_url(settings.dashboard_url),
        jsonl_path=config.telemetry.jsonl_path,
    )

    await telemetry.start()
    await _await_environment(environment)

    # Warm the model so the first decision doesn't pay cold-start latency. This
    # blocks startup, but only by a few seconds (longer on first pull).
    log.info("warming model (this can take a minute on first run)…")
    await model.warm_up(settings.model)
    telemetry.publish_status("model warm")

    decider = Decider(
        model=model,
        model_tag=settings.model,
        system_prompt=(_PROMPTS_DIR / "agent.txt").read_text(encoding="utf-8"),
        config=config,
    )
    loop = GameLoop(
        environment=environment,
        decider=decider,
        telemetry=telemetry,
        config=config,
    )

    exit_code = await _run_until_signalled(loop)

    await telemetry.close()
    await model.close()
    await environment.close()
    return exit_code


async def _run_until_signalled(loop: GameLoop) -> int:
    """Run the loop until it crashes or a shutdown signal arrives."""
    stop = asyncio.Event()
    running = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        # Some platforms (e.g. Windows) don't support loop signal handlers.
        with contextlib.suppress(NotImplementedError):
            running.add_signal_handler(sig, stop.set)

    play = asyncio.create_task(loop.run(), name="game-loop")
    wait_stop = asyncio.create_task(stop.wait(), name="stop")
    done, pending = await asyncio.wait(
        {play, wait_stop}, return_when=asyncio.FIRST_COMPLETED
    )
    for task in pending:
        task.cancel()

    if play in done and play.exception() is not None:
        log.error("game loop crashed", exc_info=play.exception())
        return 1
    return 0


def main() -> int:
    """Configure logging and run the agent until it exits."""
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        return asyncio.run(_run())
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
