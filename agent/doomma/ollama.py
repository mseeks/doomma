"""Ollama adapter: the `VisionModel` backed by the Ollama HTTP API.

A thin async wrapper around ``POST /api/generate``. The request/response shaping
is split into pure functions so it can be tested without a server; only
``generate``/`warm_up`/`close` touch the network.

We don't stream: the reply is a short reasoning trace plus one action word, and
the dashboard wants the whole ``raw_output`` anyway, so waiting for the full
reply costs nothing observable and keeps the code simple.
"""

from __future__ import annotations

import base64
import logging
import time
from collections.abc import Mapping
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from doomma.ports import ModelRequest, ModelResponse

log = logging.getLogger(__name__)

# ``-1`` means "keep the weights resident until told otherwise". Without it
# Ollama unloads the model between calls and pays a multi-second reload each
# time — the single biggest steady-state latency win (AGENTS.md §2.6).
KEEP_ALIVE = -1

_GENERATE = "/api/generate"
_WARMUP_TIMEOUT_S = 300.0
_MAX_ATTEMPTS = 3
_ERROR_PREVIEW_CHARS = 200


class OllamaError(RuntimeError):
    """Raised when an Ollama call fails (non-2xx, or retries exhausted)."""


def build_generate_payload(request: ModelRequest) -> dict[str, Any]:
    """Render a `ModelRequest` into the Ollama ``/api/generate`` JSON body.

    Frames are attached as base64 strings in the ``images`` list, in order
    (oldest→newest); Ollama presents them to the model as a sequence.
    """
    payload: dict[str, Any] = {
        "model": request.model,
        "prompt": request.prompt,
        "system": request.system,
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "think": request.sampling.think,
        "options": {
            "temperature": request.sampling.temperature,
            "num_predict": request.sampling.num_predict,
            "num_ctx": request.num_ctx,
        },
    }
    if request.frames:
        payload["images"] = [
            base64.b64encode(frame).decode("ascii") for frame in request.frames
        ]
    return payload


def parse_generate_response(
    data: Mapping[str, Any], *, latency_ms: float
) -> ModelResponse:
    """Render an Ollama ``/api/generate`` reply into a `ModelResponse`.

    When ``think`` is on, the chain-of-thought arrives in its own ``thinking``
    field (Ollama keeps it out of ``response``); we surface both.
    """
    return ModelResponse(
        text=(data.get("response") or "").strip(),
        thinking=(data.get("thinking") or "").strip(),
        latency_ms=latency_ms,
        input_tokens=int(data.get("prompt_eval_count") or 0),
        output_tokens=int(data.get("eval_count") or 0),
    )


class OllamaClient:
    """A `VisionModel` that calls Ollama over HTTP."""

    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
        )

    async def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._client.aclose()

    async def warm_up(self, model: str) -> None:
        """Force ``model`` into memory and keep it there. Best effort."""
        try:
            await self._post(
                _GENERATE,
                {
                    "model": model,
                    "prompt": "ready",
                    "keep_alive": KEEP_ALIVE,
                    "options": {"num_predict": 1, "temperature": 0.0},
                    "stream": False,
                    "think": False,
                },
                timeout=_WARMUP_TIMEOUT_S,
            )
            log.info("warmed up model %s", model)
        except Exception as exc:
            log.warning("warmup of %s failed: %s", model, exc)

    async def generate(self, request: ModelRequest) -> ModelResponse:
        """Issue one non-streaming generation and time it."""
        payload = build_generate_payload(request)
        start = time.perf_counter()
        data = await self._post(_GENERATE, payload)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return parse_generate_response(data, latency_ms=latency_ms)

    async def _post(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """POST ``payload`` to ``path``, retrying transient transport errors."""
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(_MAX_ATTEMPTS),
            wait=wait_exponential(multiplier=0.5, max=4.0),
            retry=retry_if_exception_type(
                (httpx.TransportError, httpx.RemoteProtocolError)
            ),
            reraise=True,
        ):
            with attempt:
                request_timeout = self._client.timeout if timeout is None else timeout
                response = await self._client.post(
                    path, json=payload, timeout=request_timeout
                )
                if response.status_code >= httpx.codes.BAD_REQUEST:
                    raise OllamaError(
                        f"ollama {path} returned {response.status_code}: "
                        f"{response.text[:_ERROR_PREVIEW_CHARS]}"
                    )
                result: dict[str, Any] = response.json()
                return result
        raise OllamaError("retries exhausted")  # pragma: no cover - reraise fires first
