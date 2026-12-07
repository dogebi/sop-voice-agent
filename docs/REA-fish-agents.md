# Fish Audio Voice Agents 역분석 노트

이 프로젝트는 fish.audio의 Voice Agents가 어떤 구조로 돌아가는지 확인한 뒤,
같은 파이프라인을 자체 호스팅 가능한 형태로 다시 만든 것입니다. 아래는 그 근거와
우리가 채택한/채택하지 않은 부분입니다. 관찰 시점: 2026-12.

## 1. 확인한 표면

- 에이전트 페이지는 `https://fish.audio/{locale}/app/agents/{agent_id}` 이고
  `agent_id`는 24자 hex입니다. 프론트는 React Router SPA(`/assets/agent-*.js`)로,
  HTML에는 데이터가 실리지 않습니다.
- 백엔드는 `https://api.fish.audio`, 에이전트 API는 `/v1/agent/*` 입니다.
  무인증 호출은 401 `No permission -- see authorization schemes`.
- 클라이언트 번들에서 확인한 엔드포인트:
  - `GET/PATCH /v1/agent/agents/{agent_id}/config`
  - `POST /v1/agent/agents/{agent_id}/publish`, `/versions`, `/rollback`
  - `POST /v1/agent/sessions` (세션 토큰 발급)
  - webhook tools, system tools, test-session, post-call analysis
- 문서는 마크다운으로 공개되어 있어(`docs.fish.audio/agents/*.md`) 스택을 추정이
  아니라 사양으로 확인할 수 있었습니다.

## 2. 스택

| 계층 | Fish의 기본값 | 비고 |
| --- | --- | --- |
| ASR | `deepgram:nova-3` (≈0.4 s) | 대안 `fish_audio:transcribe-stream-1` (≈0.6 s) |
| LLM | 플랫폼 모델(GPT-5.6 Luna, GPT-6 Luna, Gemini 3.5 Flash Lite, Gemma 4 26B) 또는 OpenAI 호환 custom endpoint | 기본 모델은 분당 요금에 포함 |
| TTS | `voice.tts_model` = `drama-3`(기본) / `s3-pro` / `s2.1-pro` | `voice.engine=live3`는 별도 풀듀플렉스 모델 |
| 전송 | 브라우저 세션(Web SDK `@fishaudio/agent-client`) 및 전화 | 세션 토큰 기반 |
| 과금 | 분당 $0.035 (2026-12-31까지 프로모, 정가 $0.07) + 전화 $0.01/분 + 토큰 과금 모델 | LLM은 모델에 따라 별도 |

핵심 관찰: **Live 3는 영어 전용**입니다. 한국어 세션은 자동으로 캐스케이드
(Drama 3 / S2.1 Pro)로 폴백합니다. 그래서 "ChatGPT 음성"이라는 표현은 LLM 계층에만
해당하고, 목소리는 Fish 자체 모델입니다.

## 3. 우리가 복제한 것

- 3단 캐스케이드와 턴테이킹(발화 종료 → 응답).
- 설정 필드 이름: `voice.engine`, `voice.tts_model`, `voice.voice_id`,
  `voice.speaking_language`, `asr.model`, `llm.model`, `conversation.response_wait_ms`.
- Fish TTS의 HTTP 스트리밍 호출 그대로:
  `POST /v1/tts`, `model` 헤더, `format: pcm`, `sample_rate`, `latency: low`,
  `reference_id`(= voice_id).
- 에이전트가 "문서에 근거해서만 답한다"는 원칙과 인용 표기.
- 문장 단위 TTS 시작(첫 문장이 완성되는 즉시 발화).

## 4. 복제하지 않은 것

- **Live 3 (풀듀플렉스)**: 말하면서 듣고 백채널("mm-hmm")을 넣는 모델. 공개 모델이
  아니고 영어 전용이라, 캐스케이드 + 끼어들기로 대체했습니다.
- **플랫폼 관리형 세션/과금/전화번호**: 이 프로젝트는 자체 서버에서 세션을 직접
  관리합니다. 전화 연결은 SIP 게이트웨이가 필요합니다.
- **webhook tools, 지식베이스 업로드 UI, 발행/버전 관리**: 구조는 있으나 UI는 없음.

## 5. 검증 방법 (재현 가능)

```bash
# 1) 에이전트 페이지가 콘솔 라우트인지 확인
curl -s https://fish.audio/app/agents/<id>/ | grep -o 'assets/agent-[^"]*' | head

# 2) 공개 TTS/모델 표면 확인
curl -s https://api.fish.audio/model?page_size=5 | head -c 400

# 3) 설정 조회 (키 필요) — 여기서 실제 모델이 확정된다
curl -s https://api.fish.audio/v1/agent/agents/<id>/config \
  -H "Authorization: Bearer $FISH_API_KEY"
```

`config` 응답의 `voice.engine`, `voice.tts_model`, `voice.voice_id`, `asr.model`,
`llm.model`이 그대로 우리 `agents/*.json`의 필드와 대응합니다.

## 6. 실무 메모

- 세션 생성 API(`POST /v1/agent/sessions`)는 실제 통화로 과금되므로 테스트 호출 금지.
- `GET .../config`는 draft입니다. 실제 통화는 publish된 버전으로 돌기 때문에
  버전 목록과 대조해야 정확합니다.
- 모델은 자기 이름을 모릅니다. "저는 ChatGPT입니다"는 시스템 프롬프트이거나 환각이며
  증거가 아닙니다. 확정은 config 한 번으로 끝납니다.
