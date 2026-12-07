import asyncio
import json
import struct

import pytest

from app.asr import FakeASR
from app.config import AgentConfig
from app.llm import FakeLLM
from app.pipeline import CallSession, CallState
from app.rag import SOPIndex
from app.tts import FakeTTS

from .conftest import Harness


def make_session(agent: AgentConfig, harness: Harness, *, reply: str | None = None, delay: float = 0.0):
    def asr_factory(**kwargs):
        return FakeASR(on_partial=kwargs.get("on_partial"), on_final=kwargs.get("on_final"))

    return CallSession(
        agent,
        asr_factory=asr_factory,
        llm=FakeLLM(reply, token_delay_s=delay),
        tts=FakeTTS(),
        index=SOPIndex.load(agent.sop_dir),
        send_json=harness.send_json,
        send_audio=harness.send_audio,
    )


async def test_turn_produces_text_and_audio(agent: AgentConfig, harness: Harness) -> None:
    session = make_session(agent, harness, reply="반품 배송비는 4,000원입니다. 하자 시에는 회사가 부담합니다.")
    await session.start()
    try:
        await session.on_text("반품 배송비는 얼마인가요?")
        await harness.wait_for("turn_end")
    finally:
        await session.close()

    assert harness.of_type("assistant_delta")
    assert harness.of_type("assistant_sentence")
    assert harness.audio, "no audio frames emitted"
    metrics = harness.of_type("metrics")[0]
    # Fake providers are instantaneous, so turn_ms can legitimately be 0.0.
    assert metrics["turn_ms"] >= 0
    assert metrics["sentences"] >= 2
    assert "tts_ttfb_ms" in metrics
    kinds = [event["type"] for event in harness.events]
    assert kinds.index("state") < len(kinds)


async def test_sources_are_reported(agent: AgentConfig, harness: Harness) -> None:
    session = make_session(agent, harness)
    await session.start()
    try:
        await session.on_text("반품 배송비는 누가 부담하나요?")
        await harness.wait_for("turn_end")
    finally:
        await session.close()

    sources = harness.of_type("sources")
    assert sources and sources[0]["items"]


async def test_asr_final_opens_a_turn(agent: AgentConfig, harness: Harness) -> None:
    session = make_session(agent, harness, reply="네, 확인했습니다.")
    await session.start()
    try:
        await session.on_audio(b"\x00\x01" * 1600)
        await session._asr.endpoint()
        await harness.wait_for("turn_end")
    finally:
        await session.close()
    assert harness.of_type("transcript")[-1]["final"] is True


async def test_barge_in_cancels_the_reply(agent: AgentConfig, harness: Harness) -> None:
    long_reply = " ".join(["환불은 영업일 기준으로 처리됩니다."] * 12)
    session = make_session(agent, harness, reply=long_reply, delay=0.01)
    await session.start()
    try:
        await session.on_text("환불은 언제 되나요?")
        await harness.wait_for("assistant_sentence")

        # Talk over the agent: loud 100 ms frames trip the VAD.
        loud = b"".join(struct.pack("<h", 9000) for _ in range(1600))
        await session.on_audio(loud)
        await session.on_audio(loud)
        await harness.wait_for("interrupted")

        assert session.state is CallState.LISTENING
        audio_after = len(harness.audio)
        await asyncio.sleep(0.2)
        assert len(harness.audio) <= audio_after + 1
    finally:
        await session.close()


async def test_close_is_idempotent(agent: AgentConfig, harness: Harness) -> None:
    session = make_session(agent, harness)
    await session.start()
    await session.close()
    await session.close()
    assert session.state is CallState.IDLE


async def test_metrics_are_json_serialisable(agent: AgentConfig, harness: Harness) -> None:
    session = make_session(agent, harness)
    await session.start()
    try:
        await session.on_text("배송은 며칠 걸리나요?")
        await harness.wait_for("turn_end")
    finally:
        await session.close()
    json.dumps(harness.events)
