"""The call loop: VAD -> ASR -> retrieval -> LLM -> sentence chunking -> TTS.

One ``CallSession`` per call. It is transport-agnostic: it emits JSON events
and PCM frames through two async callbacks, so the WebSocket server, a test
harness, or a SIP bridge can all drive the same code.

Turn taking
-----------
* The browser streams 16 kHz PCM in ~100 ms frames; VAD decides when the
  caller starts and stops speaking.
* The ASR final transcript opens a turn. If the caller speaks while the agent
  is thinking or talking, the turn is cancelled and the queued audio is
  flushed by the client ("barge-in").
* The LLM streams tokens; complete sentences go to TTS one at a time, so the
  first audio leaves before the reply is finished.

The pipeline is a cascade (ASR -> LLM -> TTS), which is what Fish Agents runs
for every non-English language. Full-duplex speech-to-speech is out of scope;
see docs/REA-fish-agents.md for why.
"""

from __future__ import annotations

import asyncio
import time
from enum import Enum
from typing import Awaitable, Callable, Sequence

from .chunker import SentenceChunker
from .config import AgentConfig
from .llm import LLM, LLMError, Message
from .rag import SOPIndex
from .tts import TTS
from .vad import EnergyVAD

JsonSender = Callable[[dict], Awaitable[None]]
AudioSender = Callable[[bytes], Awaitable[None]]

NO_GROUNDING_RULE = (
    "SOP 검색 결과가 없습니다. 근거를 지어내지 말고, 확인이 필요하다고 말한 뒤 "
    "담당 상담원에게 연결해 드리겠다고 안내하세요."
)
GROUNDING_RULE = (
    "아래 [사내 SOP] 발췌만 근거로 답하세요. 발췌에 없는 내용은 추측하지 말고 "
    "확인 후 안내하겠다고 말하세요. 답변은 말로 하는 것이므로 3문장 이내, "
    "목록·마크다운·이모지 없이 자연스러운 구어체로만 답하세요."
)


class CallState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class CallSession:
    def __init__(
        self,
        agent: AgentConfig,
        *,
        asr_factory: Callable[..., object],
        llm: LLM,
        tts: TTS,
        index: SOPIndex,
        send_json: JsonSender,
        send_audio: AudioSender,
        max_history_messages: int = 8,
    ) -> None:
        self.agent = agent
        self.llm = llm
        self.tts = tts
        self.index = index
        self._send_json = send_json
        self._send_audio = send_audio
        self._max_history = max_history_messages

        self.state = CallState.IDLE
        self.history: list[Message] = []
        self.last_metrics: dict[str, float] = {}

        self._vad = EnergyVAD(
            sample_rate=agent.asr.sample_rate,
            silence_ms=max(400, agent.conversation.response_wait_ms + 100),
        )
        self._asr = asr_factory(
            model=agent.asr.model,
            language=agent.asr.language,
            sample_rate=agent.asr.sample_rate,
            endpointing_ms=agent.asr.endpointing_ms,
            on_partial=lambda text: self._events.put_nowait(("partial", text)),
            on_final=lambda text: self._events.put_nowait(("final", text)),
        )
        self._events: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self._event_task: asyncio.Task | None = None
        self._turn: asyncio.Task | None = None
        self._greeting: asyncio.Task | None = None
        self._closed = False
        self._vad_end_at: float | None = None
        self._turn_started_at: float | None = None

    # ------------------------------------------------------------------ setup
    async def start(self) -> None:
        await self._asr.start()
        self._event_task = asyncio.create_task(self._dispatch_events())
        await self._send_json(
            {
                "type": "ready",
                "agent": self.agent.id,
                "voice": {
                    "engine": self.agent.voice.engine,
                    "tts_model": self.agent.voice.tts_model,
                    "voice_id": self.agent.voice.voice_id,
                    "sample_rate": self.agent.voice.sample_rate,
                },
                "asr": {"model": self.agent.asr.model, "language": self.agent.asr.language},
                "llm": {"model": self.agent.llm.model},
            }
        )
        await self._state(CallState.LISTENING)
        if self.agent.first_message:
            self._greeting = asyncio.create_task(self._greet())

    async def _greet(self) -> None:
        try:
            await self._speak(self.agent.first_message)
            self.history.append({"role": "assistant", "content": self.agent.first_message})
            await self._state(CallState.LISTENING)
        except asyncio.CancelledError:
            raise

    # ------------------------------------------------------------------ input
    async def on_audio(self, pcm: bytes) -> None:
        if self._closed:
            return
        await self._asr.push(pcm)
        event = self._vad.feed(pcm)

        if event is not None and event.kind == "start":
            if self.state in (CallState.SPEAKING, CallState.THINKING) and self.agent.conversation.interruptible:
                await self._barge_in()
            self._vad_end_at = None
            await self._state(CallState.LISTENING)
            await self._send_json({"type": "vad", "value": "speech"})
        elif event is not None and event.kind == "end":
            self._vad_end_at = time.monotonic()
            await self._send_json({"type": "vad", "value": "silence"})
            await self._asr.endpoint()

    async def on_text(self, text: str) -> None:
        """Typed input, for debugging and for callers without a microphone."""
        text = text.strip()
        if not text or self._closed:
            return
        await self._send_json({"type": "transcript", "role": "user", "text": text, "final": True})
        await self._start_turn(text)

    # --------------------------------------------------------------- dispatch
    async def _dispatch_events(self) -> None:
        while True:
            kind, text = await self._events.get()
            try:
                if kind == "partial":
                    await self._send_json(
                        {"type": "transcript", "role": "user", "text": text, "final": False}
                    )
                else:
                    await self._send_json(
                        {"type": "transcript", "role": "user", "text": text, "final": True}
                    )
                    await self._start_turn(text)
            except asyncio.CancelledError:
                raise
            except Exception:
                continue

    async def _start_turn(self, text: str) -> None:
        if self.state in (CallState.SPEAKING, CallState.THINKING):
            await self._barge_in()
        if self._greeting is not None and not self._greeting.done():
            self._greeting.cancel()
        if self._turn is not None and not self._turn.done():
            self._turn.cancel()
            await asyncio.gather(self._turn, return_exceptions=True)
        self._turn_started_at = time.monotonic()
        self._turn = asyncio.create_task(self._run_turn(text))

    # ------------------------------------------------------------------- turn
    async def _run_turn(self, user_text: str) -> None:
        started = time.monotonic()
        eou_ms = 0.0
        if self._vad_end_at is not None and self._turn_started_at is not None:
            eou_ms = (self._turn_started_at - self._vad_end_at) * 1000
        await self._state(CallState.THINKING)
        self.history.append({"role": "user", "content": user_text})

        context, citations = "", []
        if self.agent.rag.enabled:
            context, citations = self.index.context(
                user_text, self.agent.rag.top_k, self.agent.rag.max_context_chars
            )
            if citations:
                await self._send_json({"type": "sources", "items": citations})

        messages: list[Message] = [{"role": "system", "content": self._system_prompt(context)}]
        messages.extend(self.history[:-1][-self._max_history :])
        messages.append({"role": "user", "content": user_text})

        chunker = SentenceChunker()
        reply = ""
        first_token_at: float | None = None
        first_audio_at: float | None = None
        sentences = 0

        try:
            async for delta in self.llm.stream(messages):
                if first_token_at is None:
                    first_token_at = time.monotonic()
                reply += delta
                await self._send_json({"type": "assistant_delta", "text": delta})
                for sentence in chunker.feed(delta):
                    await self._speak(sentence)
                    sentences += 1
                    if first_audio_at is None:
                        first_audio_at = time.monotonic()
            for sentence in chunker.flush():
                await self._speak(sentence)
                sentences += 1
                if first_audio_at is None:
                    first_audio_at = time.monotonic()
        except asyncio.CancelledError:
            # A barge-in cancels the reply; drop the half-finished user turn
            # so the next utterance is not paired with a ghost.
            if self.history and self.history[-1] == {"role": "user", "content": user_text}:
                self.history.pop()
            raise
        except LLMError as exc:
            await self._send_json({"type": "error", "message": str(exc)})
            await self._speak("죄송합니다. 지금 답변을 만들지 못했습니다. 잠시 후 다시 말씀해 주시겠어요?")
        finally:
            if reply.strip():
                self.history.append({"role": "assistant", "content": reply.strip()})
            ended = time.monotonic()
            self.last_metrics = {
                "eou_ms": round(eou_ms, 1),
                "llm_ttft_ms": round((first_token_at - started) * 1000, 1) if first_token_at else -1.0,
                "tts_ttfb_ms": round((first_audio_at - started) * 1000, 1) if first_audio_at else -1.0,
                "turn_ms": round((ended - started) * 1000, 1),
                "sentences": float(sentences),
            }
            await self._send_json({"type": "metrics", **self.last_metrics})
            await self._send_json({"type": "turn_end"})
            if self.state != CallState.IDLE:
                await self._state(CallState.LISTENING)

    def _system_prompt(self, context: str) -> str:
        rule = GROUNDING_RULE if context else NO_GROUNDING_RULE
        parts = [self.agent.system_prompt.strip(), rule]
        if context:
            parts.append(f"[사내 SOP]\n{context}")
        return "\n\n".join(parts)

    # -------------------------------------------------------------- speaking
    async def _speak(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        await self._state(CallState.SPEAKING)
        await self._send_json({"type": "assistant_sentence", "text": text})
        async for chunk in self.tts.stream(text):
            if self._closed:
                return
            await self._send_audio(chunk)

    async def _barge_in(self) -> None:
        if self.state not in (CallState.SPEAKING, CallState.THINKING):
            return
        if self._turn is not None and not self._turn.done():
            self._turn.cancel()
            await asyncio.gather(self._turn, return_exceptions=True)
        if self._greeting is not None and not self._greeting.done():
            self._greeting.cancel()
            await asyncio.gather(self._greeting, return_exceptions=True)
        self._turn = None
        await self._send_json({"type": "interrupted"})
        await self._state(CallState.LISTENING)

    async def _state(self, state: CallState) -> None:
        if state == self.state:
            return
        self.state = state
        await self._send_json({"type": "state", "value": state.value})

    # --------------------------------------------------------------- teardown
    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in (self._turn, self._greeting):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        if self._event_task is not None:
            self._event_task.cancel()
            await asyncio.gather(self._event_task, return_exceptions=True)
        for closer in (self._asr.aclose, self.tts.aclose, self.llm.aclose):
            try:
                await closer()
            except Exception:
                pass
        self.state = CallState.IDLE
