from __future__ import annotations

import base64

import httpx
import pytest

from doomma.config import SamplingPolicy
from doomma.ollama import (
    KEEP_ALIVE,
    OllamaClient,
    OllamaError,
    build_generate_payload,
    parse_generate_response,
)
from doomma.perception import Frame
from doomma.ports import ModelRequest


def _request(*, frames: tuple[Frame, ...] = ()) -> ModelRequest:
    return ModelRequest(
        model="gemma:tag",
        system="SYS",
        prompt="PROMPT",
        frames=frames,
        sampling=SamplingPolicy(temperature=0.3, num_predict=64, think=True),
        num_ctx=3072,
    )


def test_payload_carries_sampling_and_keep_alive() -> None:
    payload = build_generate_payload(_request())
    assert payload["model"] == "gemma:tag"
    assert payload["system"] == "SYS"
    assert payload["prompt"] == "PROMPT"
    assert payload["stream"] is False
    assert payload["keep_alive"] == KEEP_ALIVE
    assert payload["think"] is True
    assert payload["options"] == {
        "temperature": 0.3,
        "num_predict": 64,
        "num_ctx": 3072,
    }


def test_payload_omits_images_when_no_frames() -> None:
    assert "images" not in build_generate_payload(_request())


def test_payload_encodes_frames_in_order() -> None:
    frames = (Frame(b"oldest"), Frame(b"newest"))
    images = build_generate_payload(_request(frames=frames))["images"]
    assert images == [
        base64.b64encode(b"oldest").decode("ascii"),
        base64.b64encode(b"newest").decode("ascii"),
    ]


def test_parse_response_strips_and_defaults() -> None:
    response = parse_generate_response(
        {
            "response": "  FORWARD  ",
            "thinking": "  think  ",
            "prompt_eval_count": 5,
            "eval_count": 2,
        },
        latency_ms=9.0,
    )
    assert response.text == "FORWARD"
    assert response.thinking == "think"
    assert response.latency_ms == 9.0
    assert (response.input_tokens, response.output_tokens) == (5, 2)


def test_parse_response_tolerates_missing_fields() -> None:
    response = parse_generate_response({}, latency_ms=1.0)
    assert response.text == ""
    assert response.thinking == ""
    assert response.input_tokens == 0
    assert response.output_tokens == 0


async def test_generate_round_trips_through_http() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(200, json={"response": "SHOOT", "eval_count": 3})

    client = OllamaClient("http://ollama:11434")
    # Swap in a mock transport so the call never leaves the process.
    client._client = httpx.AsyncClient(
        base_url="http://ollama:11434", transport=httpx.MockTransport(handler)
    )
    response = await client.generate(_request())
    await client.close()

    assert response.text == "SHOOT"
    assert response.output_tokens == 3
    assert captured["url"].endswith("/api/generate")


async def test_generate_raises_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    client = OllamaClient("http://ollama:11434")
    client._client = httpx.AsyncClient(
        base_url="http://ollama:11434", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(OllamaError, match="500"):
        await client.generate(_request())
    await client.close()
