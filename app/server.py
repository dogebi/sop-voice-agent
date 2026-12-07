"""HTTP and WebSocket entry point.

    GET  /                      browser client (mic + transcript)
    GET  /healthz               liveness, provider mode, active calls
    GET  /api/agents            agent list
    GET  /api/agents/{id}       full agent config
    GET  /api/agents/{id}/sop   indexed SOP documents
    WS   /ws/call?agent_id=...  the call: PCM up, JSON events + PCM down

Wire protocol (WebSocket)
-------------------------
client -> server
    binary          16 kHz, 16-bit mono PCM frames (~100 ms each)
    {"type":"text","text":"..."}    typed utterance (debug, no mic)
    {"type":"hangup"}

server -> client
    binary          24 kHz, 16-bit mono PCM to play
    {"type":"ready","agent":...,"voice":...,"asr":...,"llm":...}
    {"type":"state","value":"listening|thinking|speaking|idle"}
    {"type":"vad","value":"speech|silence"}
    {"type":"transcript","role":"user","text":...,"final":bool}
    {"type":"sources","items":["반품정책 § 반품 배송비", ...]}
    {"type":"assistant_delta","text":"..."}
    {"type":"assistant_sentence","text":"..."}
    {"type":"interrupted"}
    {"type":"metrics","eou_ms":...,"llm_ttft_ms":...,"tts_ttfb_ms":...,"turn_ms":...}
    {"type":"turn_end"}
    {"type":"error","message":"..."}
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .asr import FakeASR, build_asr
from .config import ROOT, AgentConfig, Settings, load_agents
from .llm import FakeLLM, OpenAICompatibleLLM
from .pipeline import CallSession
from .rag import SOPIndex
from .tts import FakeTTS, FishTTS

log = logging.getLogger("sop_voice_agent")
WEB_DIR = ROOT / "web"


class Runtime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.agents: dict[str, AgentConfig] = load_agents(ROOT / "agents")
        self.indexes: dict[str, SOPIndex] = {}
        for agent in self.agents.values():
            sop_dir = Path(agent.sop_dir)
            if not sop_dir.is_absolute():
                sop_dir = ROOT / sop_dir
            self.indexes[agent.id] = SOPIndex.load(sop_dir)
            log.info(
                "agent %s: %d SOP chunks from %s",
                agent.id,
                len(self.indexes[agent.id].chunks),
                sop_dir,
            )
        self.active_calls: set[str] = set()

    def agent(self, agent_id: str) -> AgentConfig:
        if agent_id not in self.agents:
            raise HTTPException(status_code=404, detail="unknown agent")
        return self.agents[agent_id]


def _asr_factory(agent: AgentConfig, settings: Settings):
    model = settings.asr_model or agent.asr.model
    if settings.use_fake("asr"):
        def fake(**kwargs):
            return FakeASR(
                on_partial=kwargs.get("on_partial"),
                on_final=kwargs.get("on_final"),
            )

        return fake
    if model.startswith("openai:"):
        api_key = settings.openai_api_key
        base_url = settings.llm_base_url
    else:
        api_key = settings.deepgram_api_key
        base_url = settings.llm_base_url

    def live(**kwargs):
        return build_asr(
            api_key=api_key,
            base_url=base_url,
            model=model,
            language=kwargs["language"],
            sample_rate=kwargs["sample_rate"],
            endpointing_ms=kwargs["endpointing_ms"],
            on_partial=kwargs.get("on_partial"),
            on_final=kwargs.get("on_final"),
        )

    return live


def _build_llm(agent: AgentConfig, settings: Settings):
    if settings.use_fake("llm"):
        return FakeLLM()
    return OpenAICompatibleLLM(
        base_url=settings.llm_base_url,
        api_key=settings.openai_api_key,
        model=settings.llm_model or agent.llm.model,
        temperature=agent.llm.temperature,
        max_tokens=agent.llm.max_tokens,
    )


def _build_tts(agent: AgentConfig, settings: Settings):
    if settings.use_fake("tts"):
        return FakeTTS(sample_rate=agent.voice.sample_rate)
    return FishTTS(
        api_key=settings.fish_api_key,
        voice_id=settings.fish_voice_id or agent.voice.voice_id,
        model=settings.fish_tts_model or agent.voice.tts_model,
        sample_rate=agent.voice.sample_rate,
        latency=agent.voice.latency,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = Runtime(settings)
        for provider in ("tts", "asr", "llm"):
            if settings.use_fake(provider):
                log.warning("%s provider is running in FAKE mode (no API key)", provider)
        yield

    app = FastAPI(title="SOP Voice Agent", version=__version__, lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    def runtime() -> Runtime:
        return app.state.runtime

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/healthz")
    async def healthz() -> dict:
        state = runtime()
        return {
            "ok": True,
            "version": __version__,
            "provider_mode": settings.provider_mode,
            "fake": {
                "tts": settings.use_fake("tts"),
                "asr": settings.use_fake("asr"),
                "llm": settings.use_fake("llm"),
            },
            "agents": list(state.agents),
            "active_calls": len(state.active_calls),
            "effective_models": {
                agent_id: {
                    "tts": settings.fish_tts_model or agent.voice.tts_model,
                    "asr": settings.asr_model or agent.asr.model,
                    "llm": settings.llm_model or agent.llm.model,
                }
                for agent_id, agent in state.agents.items()
            },
        }

    @app.get("/api/agents")
    async def list_agents() -> list[dict]:
        state = runtime()
        return [
            {
                "id": agent.id,
                "name": agent.name,
                "voice": agent.voice.model_dump(),
                "asr": agent.asr.model_dump(),
                "llm": {"model": agent.llm.model},
                "sop_documents": state.indexes[agent.id].documents(),
            }
            for agent in state.agents.values()
        ]

    @app.get("/api/agents/{agent_id}")
    async def get_agent(agent_id: str) -> dict:
        state = runtime()
        agent = state.agent(agent_id)
        return {
            **agent.model_dump(),
            "sop_chunks": len(state.indexes[agent_id].chunks),
        }

    @app.get("/api/agents/{agent_id}/sop")
    async def get_sop(agent_id: str) -> dict:
        index = runtime().indexes.get(agent_id)
        if index is None:
            raise HTTPException(status_code=404, detail="unknown agent")
        return {
            "documents": index.documents(),
            "chunks": [
                {"citation": chunk.citation, "chars": len(chunk.text)} for chunk in index.chunks
            ],
        }

    @app.websocket("/ws/call")
    async def call(websocket: WebSocket) -> None:
        state = runtime()
        agent_id = websocket.query_params.get("agent_id") or ""
        if agent_id not in state.agents:
            await websocket.close(code=4404, reason="unknown agent")
            return
        if len(state.active_calls) >= settings.max_sessions:
            await websocket.close(code=4429, reason="too many concurrent calls")
            return

        await websocket.accept()
        agent = state.agents[agent_id]
        session: CallSession | None = None
        call_key = f"{agent_id}:{id(websocket)}"
        state.active_calls.add(call_key)

        async def send_json(payload: dict) -> None:
            await websocket.send_text(json.dumps(payload, ensure_ascii=False))

        async def send_audio(pcm: bytes) -> None:
            await websocket.send_bytes(pcm)

        try:
            session = CallSession(
                agent,
                asr_factory=_asr_factory(agent, settings),
                llm=_build_llm(agent, settings),
                tts=_build_tts(agent, settings),
                index=state.indexes[agent_id],
                send_json=send_json,
                send_audio=send_audio,
            )
            await session.start()
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                data = message.get("bytes")
                if data is not None:
                    await session.on_audio(data)
                    continue
                text = message.get("text")
                if not text:
                    continue
                try:
                    command = json.loads(text)
                except json.JSONDecodeError:
                    continue
                kind = command.get("type")
                if kind == "text":
                    await session.on_text(str(command.get("text", "")))
                elif kind == "hangup":
                    break
        except WebSocketDisconnect:
            pass
        except Exception:  # keep the server alive; log the call's failure
            log.exception("call %s failed", call_key)
            try:
                await websocket.close(code=1011)
            except Exception:
                pass
        finally:
            state.active_calls.discard(call_key)
            if session is not None:
                await session.close()

    return app


app = create_app()


def main() -> None:
    import uvicorn

    settings = Settings.from_env()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    uvicorn.run(
        "app.server:app",
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
