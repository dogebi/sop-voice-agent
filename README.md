# SOP Voice Agent

실시간 음성 상담 에이전트. 브라우저 마이크 → **ASR** → **LLM** → **TTS** 로 이어지는
캐스케이드 파이프라인을 한 개의 WebSocket 위에서 돌리고, 답변은 사전에 넣어둔
SOP 문서에 근거해서만 만듭니다. 콜센터 상담원을 대체하거나 1차 응대를 자동화하는
용도로 쓰는 것을 전제로 만들었습니다.

Fish Audio의 Voice Agents와 같은 구조(ASR → LLM → TTS, 초당 과금형 세션,
`voice.tts_model` / `asr.model` / `llm.model` 설정)를 따르되, 자체 호스팅이 가능한
형태로 다시 구현한 것입니다. Fish API를 역분석한 내용은
[docs/REA-fish-agents.md](docs/REA-fish-agents.md)에 정리했습니다.

```
 브라우저                        서버 (FastAPI)                  외부
┌──────────────┐   WS    ┌──────────────────────────────┐
│ 마이크 16kHz ├────────►│ VAD ──► ASR ──► SOP 검색     │──► Deepgram Nova-3
│ PCM 100ms    │         │                  │           │
│              │         │                  ▼           │──► OpenAI 호환 LLM
│ 스피커 24kHz │◄────────┤ 문장 분할 ◄── LLM 스트림     │
│ PCM 재생     │  JSON+  │      │                     │──► Fish Audio TTS
└──────────────┘  PCM    │      └──► TTS 스트림        │
                         └──────────────────────────────┘
```

## 무엇이 동작하나

- **실시간 양방향**: 마이크 PCM을 100 ms 프레임으로 올리고, TTS 오디오를 문장 단위로
  바로 내려보냅니다. 첫 토큰이 아니라 첫 문장에서 말이 시작됩니다.
- **끼어들기(barge-in)**: 에이전트가 말하는 중에 고객이 말하면 진행 중인 LLM/TTS를
  취소하고 브라우저 재생 큐를 비웁니다.
- **SOP 근거 답변**: BM25 검색으로 관련 섹션만 프롬프트에 넣고, 답변마다
  `[문서 § 섹션]` 인용을 함께 보냅니다. 근거가 없으면 지어내지 않고 상담원 연결을
  안내하도록 프롬프트에 고정했습니다.
- **프로바이더 교체**: ASR/LLM/TTS 각각 인터페이스만 맞추면 됩니다. 키가 없으면
  자동으로 fake 모드로 떨어져 UI와 파이프라인 전체를 그대로 시험할 수 있습니다.
- **측정**: 턴마다 EOU 지연, LLM TTFT, TTS TTFB, 전체 턴 시간을 이벤트로 보냅니다.

## 빠른 시작 (키 없이)

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"      # Windows
# source .venv/bin/activate && pip install -e ".[dev]"   # macOS/Linux

uvicorn app.server:app --port 8000
```

브라우저에서 http://127.0.0.1:8000 을 열고 **통화 시작**을 누릅니다. 키가 없으므로
ASR은 스크립트 문장을, TTS는 삐 소리를 냅니다. 흐름·이벤트·지연 측정은 전부 실제와
같습니다. 마이크 없이 테스트하려면 하단 입력창에 문장을 넣고 Enter를 누르면 됩니다.

## 실제 프로바이더로 전환

```bash
cp .env.example .env
# FISH_API_KEY, DEEPGRAM_API_KEY, OPENAI_API_KEY 를 채웁니다
uvicorn app.server:app --port 8000
```

| 환경변수 | 기본값 | 설명 |
| --- | --- | --- |
| `FISH_API_KEY` | – | Fish Audio API 키 (`sk-fish-...`) |
| `FISH_TTS_MODEL` | 비움 | 비우면 `agents/*.json`의 `voice.tts_model` 사용. 값이 있으면 전체 에이전트에 적용 |
| `FISH_VOICE_ID` | 비움 | 위와 동일 (`voice.voice_id`) |
| `DEEPGRAM_API_KEY` | – | `asr.model=deepgram:nova-3` 일 때 사용 |
| `OPENAI_API_KEY` | – | LLM 키. `asr.model=openai:whisper-1` 이면 ASR에도 사용 |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI 호환 엔드포인트 (vLLM, Ollama 등) |
| `LLM_MODEL` | 비움 | 비우면 `agents/*.json`의 `llm.model` 사용 |
| `ASR_MODEL` | 비움 | 비우면 `agents/*.json`의 `asr.model` 사용 |
| `PROVIDER_MODE` | `auto` | `auto`(키 없으면 fake) / `live` / `fake` |
| `MAX_SESSIONS` | `32` | 동시 통화 상한 |

키 우선순위는 **셸 환경변수 > `.env` 파일**입니다(`.env`는 이미 설정된 값을 덮어쓰지 않습니다).
현재 어떤 모델·키로 떠 있는지는 `GET /healthz`의 `fake`와 `effective_models`에서 확인합니다.

## 에이전트 설정

`agents/*.json` 한 파일이 에이전트 하나입니다. 필드 이름은 Fish Agents 설정과
같춰서, 기존 에이전트 설정을 그대로 옮길 수 있게 했습니다.

```json
{
  "id": "support-ko",
  "system_prompt": "당신은 ...",
  "first_message": "안녕하세요, 고객센터입니다.",
  "voice": { "engine": "fish_tts", "tts_model": "s3-pro", "voice_id": "...",
             "speaking_language": "ko", "sample_rate": 24000 },
  "asr":   { "model": "deepgram:nova-3", "language": "ko", "endpointing_ms": 300 },
  "llm":   { "model": "gpt-4o-mini", "temperature": 0.4, "max_tokens": 320 },
  "conversation": { "response_wait_ms": 550, "interruptible": true },
  "rag":   { "enabled": true, "top_k": 4, "max_context_chars": 2600 },
  "sop_dir": "sop"
}
```

`voice.engine`은 `fish_tts`만 구현되어 있습니다. Fish의 `live3`(풀듀플렉스)는
영어 전용이고 별도 모델이라 이 프로젝트 범위 밖입니다.

## SOP 작성 규칙

`sop/` 아래 마크다운을 넣으면 재시작 시 자동 인덱싱됩니다.

- `##` 섹션이 검색 단위입니다. 섹션 제목에 고객이 쓸 법한 단어를 넣으세요.
- 한 줄에 사실 하나. 금액·기간은 숫자와 단위를 붙여 씁니다.
- 정책이 바뀌면 지우지 말고 "언제부터 바뀌었는지"를 함께 적습니다
  (`2026-09-30 이전 주문은 3,000원, 2026-10-01부터 4,000원`).
  검색은 최신 문서를 우선하지 않으므로, 날짜를 적는 것이 유일한 안전장치입니다.
- 확실하지 않은 내용은 쓰지 않습니다. 없는 내용은 "확인 후 안내"로 빠집니다.

인덱스 상태는 `GET /api/agents/{id}/sop`로 확인합니다.

## WebSocket 프로토콜

클라이언트 → 서버

| 메시지 | 의미 |
| --- | --- |
| binary | 16 kHz s16le mono PCM, 100 ms 프레임 |
| `{"type":"text","text":"..."}` | 마이크 없이 문장 입력 |
| `{"type":"hangup"}` | 통화 종료 |

서버 → 클라이언트

| 메시지 | 의미 |
| --- | --- |
| binary | 24 kHz s16le mono PCM (그대로 재생) |
| `ready` | 에이전트/보이스/모델 정보 |
| `state` | `listening` / `thinking` / `speaking` / `idle` |
| `vad` | `speech` / `silence` |
| `transcript` | 고객 발화 (interim/final) |
| `sources` | 인용 목록 |
| `assistant_delta` / `assistant_sentence` | 스트리밍 텍스트 / 발화 문장 |
| `interrupted` | 끼어들기로 취소됨 |
| `metrics` | EOU, TTFT, TTFB, 턴 시간 |
| `turn_end` | 턴 종료 |
| `error` | 오류 메시지 |

## 테스트

```bash
pytest                                  # 39개: 청커, VAD, 리샘플, BM25, 파이프라인, WS
python scripts/smoke_call.py --url ws://127.0.0.1:8000 --no-wav   # 실제 서버 e2e
```

`tests/test_server.py`는 fake 프로바이더로 WebSocket 통화 한 건을 끝까지 돌리고
오디오 프레임과 metrics가 실제로 나오는지 확인합니다.

## Docker

```bash
docker build -t sop-voice-agent .
docker run --rm -p 8000:8000 --env-file .env sop-voice-agent
```

## 지연 예산 (한국어, 실측 아님·설계 목표)

| 구간 | 목표 | 비고 |
| --- | --- | --- |
| VAD 종료 판정 | 550 ms | `conversation.response_wait_ms` |
| ASR final | 300–500 ms | Deepgram Nova-3 endpointing |
| SOP 검색 | < 5 ms | 인메모리 BM25 |
| LLM 첫 토큰 | 300–700 ms | 모델에 따라 크게 다름 |
| TTS 첫 청크 | 200–400 ms | Fish `latency: low` |
| 합계 | 1.4–2.2 s | 체감 기준. 2초를 넘기면 `response_wait_ms`부터 줄일 것 |

## 설계 결정과 한계

- **캐스케이드만 지원.** Fish의 `live3` 같은 풀듀플렉스 모델은 없습니다. 대신
  문장 단위 스트리밍과 끼어들기로 체감 지연을 줄였습니다.
- **검색은 BM25.** 형태소 분석 없이 한글 바이그램으로 버팁니다. 문서가 수백 개를
  넘으면 임베딩 검색으로 교체하는 편이 낫습니다. 지금은 4개 문서 기준으로
  정답 문서가 항상 상위 2개 안에 들어오는 수준입니다.
- **단일 프로세스.** 세션 상태가 메모리에 있습니다. 다중 인스턴스로 늘리려면
  세션 라우팅(스티키)과 공유 스토어가 필요합니다.
- **전화망 없음.** 브라우저 WebRTC/WS만 있습니다. SIP/전화 연결은 별도 게이트웨이가
  필요합니다(SIP → PCM 8kHz → 이 파이프라인).
- **개인정보.** 주문번호·이름 등은 대화 기록에 남습니다. 운영 시 로그 보존 기간과
  마스킹을 먼저 정하세요. 현재 코드는 원문을 그대로 메모리에 두고 디스크에 쓰지
  않습니다.

## 다음 단계

- [ ] 문장 단위 TTS 프리페치(현재는 문장마다 순차 합성)
- [ ] 세션 레코딩과 상담 요약(LLM post-call analysis)
- [ ] 도구 호출(주문 조회 webhook) — Fish의 webhook tools에 해당
- [ ] SIP/전화 게이트웨이, 8 kHz 경로
- [ ] 임베딩 검색 + 리랭커

## 라이선스

MIT
