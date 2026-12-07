from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from app.config import AgentConfig
from app.rag import SOPIndex

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def agent() -> AgentConfig:
    return AgentConfig(
        id="test-agent",
        name="테스트 상담원",
        system_prompt="당신은 테스트 상담원입니다.",
        first_message="",
        sop_dir=str(ROOT / "sop"),
        llm={"model": "fake", "base_url": "http://localhost"},
    )


@pytest.fixture
def index() -> SOPIndex:
    return SOPIndex.load(ROOT / "sop")


class Harness:
    """Collects the events a CallSession emits, like a WebSocket would."""

    def __init__(self) -> None:
        self.events: list[dict] = []
        self.audio: list[bytes] = []

    async def send_json(self, payload: dict) -> None:
        self.events.append(payload)

    async def send_audio(self, pcm: bytes) -> None:
        self.audio.append(pcm)

    def of_type(self, kind: str) -> list[dict]:
        return [event for event in self.events if event.get("type") == kind]

    async def wait_for(self, kind: str, timeout: float = 5.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for event in self.events:
                if event.get("type") == kind:
                    return event
            await asyncio.sleep(0.01)
        raise AssertionError(f"no {kind!r} event; got {[e.get('type') for e in self.events]}")


@pytest.fixture
def harness() -> Harness:
    return Harness()
