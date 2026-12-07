"""Contract tests for the live providers, using a mock transport.

These assert the exact requests Fish/OpenAI/Deepgram will see: endpoint,
headers (including the ``model`` header Fish uses instead of a body field),
and the streaming parsers. No network, no keys.
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.asr import OpenAIASR
from app.llm import LLMError, OpenAICompatibleLLM
from app.tts import FishTTS


def mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_fish_tts_request_shape() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"\x01\x02" * 400)

    client = mock_client(handler)
    tts = FishTTS(api_key="sk-fish-test", voice_id="abc123", model="drama-3", client=client)
    chunks = [chunk async for chunk in tts.stream("안녕하세요")]
    await tts.aclose()

    assert seen["path"] == "/v1/tts"
    assert seen["headers"]["model"] == "drama-3"
    assert seen["headers"]["authorization"] == "Bearer sk-fish-test"
    assert seen["body"]["reference_id"] == "abc123"
    assert seen["body"]["format"] == "pcm"
    assert seen["body"]["sample_rate"] == 24_000
    assert seen["body"]["latency"] == "low"
    assert seen["body"]["text"] == "안녕하세요"
    assert b"".join(chunks) == b"\x01\x02" * 400


async def test_fish_tts_raises_on_http_error() -> None:
    client = mock_client(lambda request: httpx.Response(401, json={"error": "no"}))
    tts = FishTTS(api_key="bad", voice_id="x", client=client)
    with pytest.raises(httpx.HTTPStatusError):
        [chunk async for chunk in tts.stream("hi")]
    await tts.aclose()


async def test_llm_stream_parses_sse() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        events = [
            {"choices": [{"delta": {"content": "안녕"}}]},
            {"choices": [{"delta": {"content": "하세요"}}]},
            {"choices": [{"delta": {}}]},
        ]
        body = "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events)
        body += "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    client = mock_client(handler)
    llm = OpenAICompatibleLLM(
        base_url="https://llm.test/v1", api_key="sk-test", model="gpt-4o-mini", client=client
    )
    out = "".join([chunk async for chunk in llm.stream([{"role": "user", "content": "hi"}])])
    await llm.aclose()

    assert out == "안녕하세요"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["stream"] is True
    assert seen["body"]["model"] == "gpt-4o-mini"


async def test_llm_http_error_becomes_llm_error() -> None:
    client = mock_client(lambda request: httpx.Response(500, text="boom"))
    llm = OpenAICompatibleLLM(base_url="https://llm.test/v1", api_key="k", model="m", client=client)
    with pytest.raises(LLMError):
        [chunk async for chunk in llm.stream([{"role": "user", "content": "hi"}])]
    await llm.aclose()


async def test_openai_asr_posts_wav_and_reports_text() -> None:
    seen: dict = {}
    finals: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["content_type"] = request.headers["content-type"]
        seen["body"] = request.content
        return httpx.Response(200, json={"text": "반품 배송비 문의입니다"})

    client = mock_client(handler)
    asr = OpenAIASR(
        api_key="sk-test",
        base_url="https://api.openai.com/v1",
        on_final=finals.append,
        client=client,
    )
    await asr.start()
    await asr.push(b"\x00\x01" * 9000)  # ~0.56 s at 16 kHz
    await asr.endpoint()
    await asr.aclose()

    assert seen["path"] == "/v1/audio/transcriptions"
    assert "multipart/form-data" in seen["content_type"]
    assert b"RIFF" in seen["body"]
    assert finals == ["반품 배송비 문의입니다"]


async def test_openai_asr_ignores_too_short_audio() -> None:
    calls: list[int] = []
    finals: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json={"text": "x"})

    asr = OpenAIASR(api_key="k", on_final=finals.append, client=mock_client(handler))
    await asr.push(b"\x00\x01" * 10)
    await asr.endpoint()
    await asr.aclose()

    assert calls == [] and finals == []
