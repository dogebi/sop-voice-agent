"""LLM providers: one OpenAI-compatible client, plus a deterministic fake.

Any endpoint that speaks ``POST /chat/completions`` with SSE works: OpenAI,
vLLM, Ollama, LiteLLM, a company gateway. That is the same contract Fish
Audio's custom-LLM option uses, so an agent config maps over unchanged.
"""

from __future__ import annotations

import asyncio
import json
import random
from typing import AsyncIterator, Protocol, Sequence

import httpx

Message = dict[str, str]


class LLMError(RuntimeError):
    """The model could not produce a reply."""


class LLM(Protocol):
    def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]: ...

    async def aclose(self) -> None: ...


class OpenAICompatibleLLM:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.5,
        max_tokens: int = 320,
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=10.0)
        )
        self._owns_client = client is None

    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            async with self._client.stream(
                "POST", f"{self.base_url}/chat/completions", json=payload, headers=headers
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", "replace")[:400]
                    raise LLMError(f"LLM HTTP {response.status_code}: {body}")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        if data == "[DONE]":
                            break
                        continue
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        yield content
        except httpx.HTTPError as exc:  # network, timeout, protocol
            raise LLMError(f"LLM request failed: {exc}") from exc

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class FakeLLM:
    """Deterministic stand-in used in tests and in key-less demo mode."""

    def __init__(self, reply: str | None = None, *, token_delay_s: float = 0.0) -> None:
        self.reply = reply
        self.token_delay_s = token_delay_s

    def _compose(self, messages: Sequence[Message]) -> str:
        if self.reply is not None:
            return self.reply
        question = ""
        for message in reversed(messages):
            if message["role"] == "user":
                question = message["content"]
                break
        context = messages[0]["content"] if messages else ""
        if "[" in context and "§" in context:
            return (
                "확인했습니다. 문의하신 내용은 사내 SOP 기준으로 안내드릴 수 있습니다. "
                "정확한 적용을 위해 주문번호를 말씀해 주시겠어요?"
            )
        return (
            f"죄송합니다. '{question[:40]}'에 대한 근거를 SOP에서 찾지 못했습니다. "
            "담당 상담원에게 연결해 드릴까요?"
        )

    async def stream(self, messages: Sequence[Message]) -> AsyncIterator[str]:
        text = self._compose(messages)
        chunk = ""
        for char in text:
            chunk += char
            if len(chunk) >= 6 or char in ".!?다요 ":
                yield chunk
                chunk = ""
                if self.token_delay_s:
                    await asyncio.sleep(self.token_delay_s * random.uniform(0.5, 1.5))
        if chunk:
            yield chunk

    async def aclose(self) -> None:
        return None
