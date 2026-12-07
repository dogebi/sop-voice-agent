"""ASR providers.

``DeepgramASR`` streams 16 kHz audio to Nova-3 and gets interim plus
endpointed finals back -- the same recogniser Fish Agents uses by default.
``OpenAIASR`` is the low-effort fallback: it buffers one utterance and posts
it to ``/audio/transcriptions``. ``FakeASR`` returns a scripted transcript so
the pipeline, the browser UI and CI can run with no keys.
"""

from __future__ import annotations

import asyncio
import json
from typing import Callable, Protocol

import httpx
import websockets

from . import audio

PartialCallback = Callable[[str], None]
FinalCallback = Callable[[str], None]


class ASRStream(Protocol):
    async def start(self) -> None: ...

    async def push(self, pcm: bytes) -> None: ...

    async def endpoint(self) -> None: ...

    async def aclose(self) -> None: ...


class DeepgramASR:
    """Streaming recognition with server-side endpointing."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "nova-3",
        language: str = "ko",
        sample_rate: int = 16_000,
        endpointing_ms: int = 300,
        on_partial: PartialCallback | None = None,
        on_final: FinalCallback | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.language = language
        self.sample_rate = sample_rate
        self.endpointing_ms = endpointing_ms
        self.on_partial = on_partial or (lambda _t: None)
        self.on_final = on_final or (lambda _t: None)
        self._ws = None
        self._reader: asyncio.Task | None = None
        self._last_partial = ""
        self._last_final = ""

    def _url(self) -> str:
        params = {
            "encoding": "linear16",
            "sample_rate": str(self.sample_rate),
            "channels": "1",
            "model": self.model.split(":")[-1],
            "language": self.language,
            "interim_results": "true",
            "endpointing": str(self.endpointing_ms),
            "utt_split": "0.8",
            "utterance_end_ms": "1000",
            "vad_events": "true",
            "smart_format": "true",
        }
        query = "&".join(f"{key}={value}" for key, value in params.items())
        return f"wss://api.deepgram.com/v1/listen?{query}"

    async def start(self) -> None:
        headers = {"Authorization": f"Token {self.api_key}"}
        try:
            self._ws = await websockets.connect(
                self._url(), additional_headers=headers, ping_interval=20, max_size=None
            )
        except TypeError:  # websockets < 12
            self._ws = await websockets.connect(
                self._url(), extra_headers=headers, ping_interval=20, max_size=None
            )
        self._reader = asyncio.create_task(self._read())

    async def push(self, pcm: bytes) -> None:
        if self._ws is not None:
            await self._ws.send(pcm)

    async def endpoint(self) -> None:
        # Deepgram endpoints on silence; nothing to do. The pipeline still
        # uses this hook so utterance-based providers can flush.
        return None

    async def _read(self) -> None:
        assert self._ws is not None
        async for raw in self._ws:
            try:
                event = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                continue
            kind = event.get("type")
            if kind == "Results":
                alternatives = (event.get("channel") or {}).get("alternatives") or [{}]
                text = (alternatives[0].get("transcript") or "").strip()
                if not text:
                    continue
                if event.get("is_final"):
                    self._last_partial = text
                    if event.get("speech_final"):
                        self._emit_final(text)
                    else:
                        self.on_partial(text)
            elif kind == "UtteranceEnd":
                if self._last_partial:
                    self._emit_final(self._last_partial)

    def _emit_final(self, text: str) -> None:
        text = text.strip()
        if text and text != self._last_final:
            self._last_final = text
            self.on_final(text)

    async def aclose(self) -> None:
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "CloseStream"}))
            except Exception:
                pass
        if self._reader is not None:
            self._reader.cancel()
            try:
                await self._reader
            except (asyncio.CancelledError, Exception):
                pass
        if self._ws is not None:
            await self._ws.close()


class OpenAIASR:
    """Utterance-based fallback using the OpenAI transcription endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "whisper-1",
        language: str = "ko",
        sample_rate: int = 16_000,
        on_partial: PartialCallback | None = None,
        on_final: FinalCallback | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.language = language
        self.sample_rate = sample_rate
        self.on_partial = on_partial or (lambda _t: None)
        self.on_final = on_final or (lambda _t: None)
        self._buffer = bytearray()
        self._client = client or httpx.AsyncClient(timeout=30.0)
        self._owns_client = client is None

    async def start(self) -> None:
        return None

    async def push(self, pcm: bytes) -> None:
        self._buffer.extend(pcm)

    async def endpoint(self) -> None:
        if len(self._buffer) < self.sample_rate:  # under ~0.5 s of audio
            self._buffer.clear()
            return
        wav = audio.to_wav(bytes(self._buffer), self.sample_rate)
        self._buffer.clear()
        files = {"file": ("utterance.wav", wav, "audio/wav")}
        data = {"model": self.model, "language": self.language, "response_format": "json"}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            response = await self._client.post(
                f"{self.base_url}/audio/transcriptions", headers=headers, files=files, data=data
            )
            response.raise_for_status()
            text = (response.json().get("text") or "").strip()
        except (httpx.HTTPError, ValueError):
            return
        if text:
            self.on_final(text)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class FakeASR:
    """Returns a fixed transcript when the caller stops speaking."""

    def __init__(
        self,
        *,
        script: str = "반품 배송비는 누가 부담하나요?",
        on_partial: PartialCallback | None = None,
        on_final: FinalCallback | None = None,
    ) -> None:
        self.script = script
        self.on_partial = on_partial or (lambda _t: None)
        self.on_final = on_final or (lambda _t: None)
        self._frames = 0
        self._done = False

    async def start(self) -> None:
        return None

    async def push(self, pcm: bytes) -> None:
        self._frames += 1
        if self._frames == 4 and self.script:
            self.on_partial(self.script[: max(4, len(self.script) // 2)])

    async def endpoint(self) -> None:
        if not self._done and self.script:
            self._done = True
            self.on_final(self.script)

    async def aclose(self) -> None:
        return None


def build_asr(
    *,
    model: str,
    api_key: str,
    language: str,
    sample_rate: int,
    endpointing_ms: int,
    base_url: str = "https://api.openai.com/v1",
    on_partial: PartialCallback | None = None,
    on_final: FinalCallback | None = None,
) -> ASRStream:
    if model.startswith("deepgram:"):
        return DeepgramASR(
            api_key=api_key,
            model=model,
            language=language,
            sample_rate=sample_rate,
            endpointing_ms=endpointing_ms,
            on_partial=on_partial,
            on_final=on_final,
        )
    if model.startswith("openai:"):
        return OpenAIASR(
            api_key=api_key,
            base_url=base_url,
            model=model.split(":", 1)[1],
            language=language,
            sample_rate=sample_rate,
            on_partial=on_partial,
            on_final=on_final,
        )
    raise ValueError(f"unsupported ASR model: {model}")
