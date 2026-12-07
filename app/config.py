"""Agent configuration and environment settings.

The field names mirror the Fish Audio Agents configuration so an existing
agent can be mapped onto this project without translation:

    voice.engine / voice.tts_model / voice.voice_id / voice.speaking_language
    asr.model / asr.language
    llm.model / llm.base_url
    conversation.response_wait_ms / interruption_sensitivity
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


def _project_root() -> Path:
    """Where agents/, sop/ and web/ live.

    Prefers the working directory (or one of its parents) so the server can be
    started from anywhere inside a checkout, and falls back to the package's
    parent when it is installed into site-packages (Docker copies the folders
    next to ``app/``).
    """
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "agents").is_dir() and (candidate / "web").is_dir():
            return candidate
    return Path(__file__).resolve().parent.parent


ROOT = _project_root()

load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


class Settings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    provider_mode: Literal["auto", "fake", "live"] = "auto"
    max_sessions: int = 32

    fish_api_key: str = ""
    fish_tts_model: str = "s3-pro"
    fish_voice_id: str = "802e3bc2b27e49c2995d23ef70e6ac89"

    deepgram_api_key: str = ""
    asr_model: str = "deepgram:nova-3"
    asr_language: str = "ko"

    openai_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=_env("HOST", "0.0.0.0"),
            port=int(_env("PORT", "8000")),
            provider_mode=_env("PROVIDER_MODE", "auto") or "auto",
            max_sessions=int(_env("MAX_SESSIONS", "32")),
            fish_api_key=_env("FISH_API_KEY"),
            fish_tts_model=_env("FISH_TTS_MODEL", "s3-pro"),
            fish_voice_id=_env("FISH_VOICE_ID", "802e3bc2b27e49c2995d23ef70e6ac89"),
            deepgram_api_key=_env("DEEPGRAM_API_KEY"),
            asr_model=_env("ASR_MODEL", "deepgram:nova-3"),
            asr_language=_env("ASR_LANGUAGE", "ko"),
            openai_api_key=_env("OPENAI_API_KEY"),
            llm_base_url=_env("LLM_BASE_URL", "https://api.openai.com/v1"),
            llm_model=_env("LLM_MODEL", "gpt-4o-mini"),
        )

    def use_fake(self, provider: str) -> bool:
        """Whether a provider runs in fake mode."""
        if self.provider_mode == "fake":
            return True
        if self.provider_mode == "live":
            return False
        keys = {
            "tts": self.fish_api_key,
            "asr": self.deepgram_api_key or self.openai_api_key,
            "llm": self.openai_api_key,
        }
        return not bool(keys.get(provider, ""))


class VoiceConfig(BaseModel):
    engine: Literal["fish_tts", "live3"] = "fish_tts"
    tts_model: str = "s3-pro"
    voice_id: str = "802e3bc2b27e49c2995d23ef70e6ac89"
    speaking_language: str = "ko"
    sample_rate: int = 24_000
    latency: Literal["low", "balanced", "normal"] = "low"


class ASRConfig(BaseModel):
    model: str = "deepgram:nova-3"
    language: str = "ko"
    sample_rate: int = 16_000
    endpointing_ms: int = 300


class LLMConfig(BaseModel):
    provider: str = "openai-compatible"
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    temperature: float = 0.5
    max_tokens: int = 320


class ConversationConfig(BaseModel):
    # How long the agent waits after the caller pauses before replying.
    response_wait_ms: int = 550
    max_response_wait_ms: int = 3_000
    interruptible: bool = True
    # Speech energy that counts as a barge-in while the agent is talking.
    barge_in_ratio: float = 2.2
    # Below this much speech we treat it as noise, not an interruption.
    barge_in_min_speech_ms: int = 180


class RAGConfig(BaseModel):
    enabled: bool = True
    top_k: int = 4
    max_context_chars: int = 2_600
    # When the best hit is below this score the agent says it will hand over.
    min_score: float = 1.2


class AgentConfig(BaseModel):
    id: str
    name: str = "상담원"
    system_prompt: str
    first_message: str = ""
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    sop_dir: str = "sop"

    @field_validator("id")
    @classmethod
    def _slug(cls, value: str) -> str:
        if not value or "/" in value or " " in value:
            raise ValueError("agent id must be a non-empty slug without spaces or slashes")
        return value


def load_agents(directory: Path | str) -> dict[str, AgentConfig]:
    """Load every ``agents/*.json`` file into memory, keyed by agent id."""
    directory = Path(directory)
    agents: dict[str, AgentConfig] = {}
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        agent = AgentConfig(**data)
        agents[agent.id] = agent
    if not agents:
        raise RuntimeError(f"no agent configs found in {directory}")
    return agents
