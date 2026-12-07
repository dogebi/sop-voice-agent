import json

import pytest
from fastapi.testclient import TestClient

from app.config import ROOT, Settings, load_agents
from app.server import _build_llm, _build_tts, create_app


@pytest.fixture
def client() -> TestClient:
    settings = Settings(provider_mode="fake")
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_healthz(client: TestClient) -> None:
    body = client.get("/healthz").json()
    assert body["ok"] is True
    assert "support-ko" in body["agents"]
    assert body["fake"] == {"tts": True, "asr": True, "llm": True}
    # No env overrides in the fixture: the agent JSON values win.
    assert body["effective_models"]["support-ko"] == {
        "tts": "s3-pro",
        "asr": "deepgram:nova-3",
        "llm": "gpt-4o-mini",
    }


def test_agents_list(client: TestClient) -> None:
    agents = client.get("/api/agents").json()
    assert agents[0]["id"] == "support-ko"
    assert "01-returns" in agents[0]["sop_documents"]


def test_agent_config(client: TestClient) -> None:
    body = client.get("/api/agents/support-ko").json()
    assert body["voice"]["tts_model"] == "s3-pro"
    assert body["asr"]["model"] == "deepgram:nova-3"
    assert body["sop_chunks"] > 0


def test_sop_endpoint(client: TestClient) -> None:
    body = client.get("/api/agents/support-ko/sop").json()
    assert len(body["documents"]) >= 4
    assert all("citation" in chunk for chunk in body["chunks"])


def test_unknown_agent(client: TestClient) -> None:
    assert client.get("/api/agents/nope").status_code == 404
    assert client.get("/api/agents/nope/sop").status_code == 404


def test_index_page(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "SOP Voice Agent" in response.text


def test_call_flow_over_websocket(client: TestClient) -> None:
    with client.websocket_connect("/ws/call?agent_id=support-ko") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["voice"]["sample_rate"] == 24_000

        ws.send_text(json.dumps({"type": "text", "text": "반품 배송비는 얼마인가요?"}))

        got_audio = False
        got_metrics = False
        got_turn_end = False
        for _ in range(200):
            message = ws.receive()
            if message["type"] == "websocket.close":
                break
            if message.get("bytes"):
                got_audio = True
                continue
            event = json.loads(message["text"])
            if event["type"] == "metrics":
                got_metrics = True
            elif event["type"] == "turn_end":
                got_turn_end = True
                break

        assert got_audio, "no audio frames from TTS"
        assert got_metrics
        assert got_turn_end


def test_unknown_agent_closes_socket(client: TestClient) -> None:
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/call?agent_id=nope") as ws:
            ws.receive_json()


async def test_env_model_overrides_apply_to_providers() -> None:
    settings = Settings(
        provider_mode="live",
        fish_api_key="sk-fish-test",
        deepgram_api_key="dg-test",
        openai_api_key="sk-test",
        fish_tts_model="drama-3",
        fish_voice_id="voice-123",
        asr_model="deepgram:nova-3",
        llm_model="gpt-x",
    )
    agent = load_agents(ROOT / "agents")["support-ko"]
    tts = _build_tts(agent, settings)
    llm = _build_llm(agent, settings)
    try:
        assert (tts.model, tts.voice_id) == ("drama-3", "voice-123")
        assert llm.model == "gpt-x"
    finally:
        await tts.aclose()
        await llm.aclose()


def test_env_model_overrides_can_be_empty() -> None:
    settings = Settings(provider_mode="fake")
    agent = load_agents(ROOT / "agents")["support-ko"]
    assert settings.fish_tts_model == "" and settings.llm_model == ""
    assert (settings.fish_tts_model or agent.voice.tts_model) == "s3-pro"
