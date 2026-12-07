"""TTS providers.

``FishTTS`` calls Fish Audio's streaming endpoint and asks for raw PCM at the
agent's sample rate, so the bytes can go straight to the browser with no
decode step:

    POST https://api.fish.audio/v1/tts
    headers: Authorization: Bearer sk-fish-..., model: s3-pro
    body: {text, reference_id, format: "pcm", sample_rate, latency: "low"}

``FakeTTS`` synthesises a short tone per sentence. It exists so the pipeline,
the browser and CI run end-to-end without a key -- the timing and the message
flow are real, only the audio is a beep.
"""

from __future__ import annotations

import asyncio
import math
import struct
from typing import AsyncIterator, Protocol

import httpx


class TTS(Protocol):
    sample_rate: int

    def stream(self, text: str) -> AsyncIterator[bytes]: ...

    async def aclose(self) -> None: ...


class FishTTS:
    def __init__(
        self,
        *,
        api_key: str,
        voice_id: str,
        model: str = "s3-pro",
        sample_rate: int = 24_000,
        base_url: str = "https://api.fish.audio",
        latency: str = "low",
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.voice_id = voice_id
        self.model = model
        self.sample_rate = sample_rate
        self.base_url = base_url.rstrip("/")
        self.latency = latency
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=10.0)
        )
        self._owns_client = client is None

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        payload = {
            "text": text,
            "reference_id": self.voice_id,
            "format": "pcm",
            "sample_rate": self.sample_rate,
            "latency": self.latency,
            "chunk_length": 200,
            "min_chunk_length": 50,
            "normalize": True,
            "condition_on_previous_chunks": True,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "model": self.model,
        }
        async with self._client.stream(
            "POST", f"{self.base_url}/v1/tts", json=payload, headers=headers
        ) as response:
            response.raise_for_status()
            async for chunk in response.aiter_bytes(2048):
                if chunk:
                    yield chunk

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class FakeTTS:
    """Deterministic tone generator: one 220 Hz beep per sentence."""

    def __init__(self, *, sample_rate: int = 24_000, max_seconds: float = 1.2) -> None:
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        seconds = min(self.max_seconds, max(0.18, len(text) * 0.03))
        total = int(self.sample_rate * seconds)
        step = max(1, int(self.sample_rate * 0.02))  # 20 ms chunks
        for start in range(0, total, step):
            frames = bytearray()
            for index in range(start, min(total, start + step)):
                envelope = math.sin(math.pi * index / total) ** 0.5
                value = int(6000 * envelope * math.sin(2 * math.pi * 220 * index / self.sample_rate))
                frames += struct.pack("<h", value)
            yield bytes(frames)
            await asyncio.sleep(0)  # keep cancellation responsive

    async def aclose(self) -> None:
        return None
