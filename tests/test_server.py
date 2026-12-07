import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.server import create_app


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
