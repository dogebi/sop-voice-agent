const $ = (id) => document.getElementById(id);

const ui = {
  agent: $("agentSelect"),
  start: $("startBtn"),
  hangup: $("hangupBtn"),
  status: $("statusText"),
  dot: $("dot"),
  level: $("level"),
  mode: $("modeBadge"),
  transcript: $("transcript"),
  text: $("textInput"),
  send: $("sendBtn"),
  mEou: $("mEou"),
  mTtft: $("mTtft"),
  mTts: $("mTts"),
  mTurn: $("mTurn"),
  mModel: $("mModel"),
};

let ws = null;
let ctx = null;
let stream = null;
let worklet = null;
let analyser = null;
let rafId = 0;
let playhead = 0;
let activeSources = [];
let currentAgentBubble = null;
let currentUserBubble = null;
let sampleRateOut = 24000;

async function loadAgents() {
  const res = await fetch("/api/agents");
  const agents = await res.json();
  ui.agent.innerHTML = "";
  for (const agent of agents) {
    const option = document.createElement("option");
    option.value = agent.id;
    option.textContent = `${agent.name} (${agent.id})`;
    ui.agent.appendChild(option);
  }
  const health = await fetch("/healthz").then((r) => r.json()).catch(() => null);
  if (health) {
    const fake = Object.entries(health.fake).filter(([, v]) => v).map(([k]) => k);
    ui.mode.textContent = fake.length ? `FAKE: ${fake.join(", ")} (키 없음)` : "LIVE providers";
    ui.mode.style.color = fake.length ? "var(--warn)" : "var(--muted)";
  }
}

function setStatus(text, kind) {
  ui.status.textContent = text;
  ui.dot.className = "dot" + (kind ? " " + kind : "");
}

function addTurn(role, text, final = true) {
  const wrap = document.createElement("div");
  wrap.className = `turn ${role}`;
  const who = document.createElement("div");
  who.className = "who";
  who.textContent = role === "user" ? "고객" : "상담원";
  const bubble = document.createElement("div");
  bubble.className = "bubble" + (final ? "" : " interim");
  bubble.textContent = text;
  wrap.appendChild(who);
  wrap.appendChild(bubble);
  ui.transcript.appendChild(wrap);
  ui.transcript.scrollTop = ui.transcript.scrollHeight;
  return { wrap, bubble };
}

function addSources(wrap, items) {
  const box = document.createElement("div");
  box.className = "sources";
  for (const item of items) {
    const chip = document.createElement("span");
    chip.textContent = item;
    box.appendChild(chip);
  }
  wrap.appendChild(box);
}

function handleJson(msg) {
  switch (msg.type) {
    case "ready":
      sampleRateOut = msg.voice?.sample_rate || 24000;
      ui.mModel.textContent = `${msg.llm?.model || "?"} / ${msg.voice?.tts_model || "?"}`;
      setStatus("통화 중", "live");
      break;
    case "state":
      setStatus(
        { listening: "듣는 중", thinking: "생각 중", speaking: "말하는 중", idle: "대기" }[msg.value] || msg.value,
        msg.value === "speaking" ? "speaking" : msg.value === "thinking" ? "thinking" : "live"
      );
      break;
    case "transcript":
      if (msg.role !== "user") break;
      if (!msg.final) {
        if (!currentUserBubble) currentUserBubble = addTurn("user", msg.text, false);
        else {
          currentUserBubble.bubble.textContent = msg.text;
          currentUserBubble.bubble.classList.add("interim");
        }
      } else {
        if (currentUserBubble) {
          currentUserBubble.bubble.textContent = msg.text;
          currentUserBubble.bubble.classList.remove("interim");
          currentUserBubble = null;
        } else {
          addTurn("user", msg.text, true);
        }
      }
      break;
    case "sources":
      if (currentAgentBubble) addSources(currentAgentBubble.wrap, msg.items);
      break;
    case "assistant_delta":
      if (!currentAgentBubble) currentAgentBubble = addTurn("agent", "", true);
      currentAgentBubble.bubble.textContent += msg.text;
      ui.transcript.scrollTop = ui.transcript.scrollHeight;
      break;
    case "assistant_sentence":
      if (!currentAgentBubble) currentAgentBubble = addTurn("agent", "", true);
      break;
    case "interrupted":
      flushAudio();
      currentAgentBubble = null;
      break;
    case "turn_end":
      currentAgentBubble = null;
      break;
    case "metrics":
      ui.mEou.textContent = `${Math.round(msg.eou_ms)}ms`;
      ui.mTtft.textContent = msg.llm_ttft_ms >= 0 ? `${Math.round(msg.llm_ttft_ms)}ms` : "–";
      ui.mTts.textContent = msg.tts_ttfb_ms >= 0 ? `${Math.round(msg.tts_ttfb_ms)}ms` : "–";
      ui.mTurn.textContent = `${Math.round(msg.turn_ms)}ms`;
      break;
    case "error":
      setStatus(msg.message, "thinking");
      break;
    default:
      break;
  }
}

function playPcm(arrayBuffer) {
  if (!ctx) return;
  const pcm = new Int16Array(arrayBuffer);
  if (!pcm.length) return;
  const buffer = ctx.createBuffer(1, pcm.length, sampleRateOut);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) channel[i] = pcm[i] / 0x8000;
  const node = ctx.createBufferSource();
  node.buffer = buffer;
  node.connect(ctx.destination);
  const now = ctx.currentTime;
  const startAt = Math.max(now + 0.02, playhead);
  node.start(startAt);
  playhead = startAt + buffer.duration;
  activeSources.push(node);
  node.onended = () => {
    activeSources = activeSources.filter((item) => item !== node);
  };
}

function flushAudio() {
  for (const node of activeSources) {
    try {
      node.stop();
    } catch (_) {}
  }
  activeSources = [];
  playhead = ctx ? ctx.currentTime : 0;
}

async function startCall() {
  if (!ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
  }
  await ctx.resume();
  if (!worklet) {
    await ctx.audioWorklet.addModule("/static/pcm-worklet.js");
  }
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });

  const source = ctx.createMediaStreamSource(stream);
  worklet = new AudioWorkletNode(ctx, "pcm-capture", {
    processorOptions: { targetRate: 16000 },
    numberOfOutputs: 1,
  });
  const mute = ctx.createGain();
  mute.gain.value = 0;
  source.connect(worklet);
  worklet.connect(mute).connect(ctx.destination);

  analyser = ctx.createAnalyser();
  analyser.fftSize = 512;
  source.connect(analyser);
  const data = new Uint8Array(analyser.fftSize);

  const agentId = ui.agent.value;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/call?agent_id=${encodeURIComponent(agentId)}`);
  ws.binaryType = "arraybuffer";

  ws.onopen = () => {
    setStatus("연결됨", "live");
    ui.start.disabled = true;
    ui.hangup.disabled = false;
  };
  ws.onclose = () => {
    setStatus("연결 종료", "");
    ui.start.disabled = false;
    ui.hangup.disabled = true;
    flushAudio();
  };
  ws.onerror = () => setStatus("연결 오류", "thinking");
  ws.onmessage = (event) => {
    if (typeof event.data === "string") handleJson(JSON.parse(event.data));
    else playPcm(event.data);
  };

  worklet.port.onmessage = (event) => {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(event.data);
  };

  const tick = () => {
    analyser.getByteTimeDomainData(data);
    let peak = 0;
    for (let i = 0; i < data.length; i++) peak = Math.max(peak, Math.abs(data[i] - 128) / 128);
    ui.level.style.width = `${Math.min(100, Math.round(peak * 160))}%`;
    rafId = requestAnimationFrame(tick);
  };
  tick();
}

function hangup() {
  if (ws) {
    try {
      ws.send(JSON.stringify({ type: "hangup" }));
    } catch (_) {}
    ws.close();
  }
  cancelAnimationFrame(rafId);
  if (stream) stream.getTracks().forEach((track) => track.stop());
  if (worklet) worklet.disconnect();
  worklet = null;
  stream = null;
  flushAudio();
  ui.start.disabled = false;
  ui.hangup.disabled = true;
  setStatus("연결 안 됨", "");
}

function sendText() {
  const text = ui.text.value.trim();
  if (!text) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    setStatus("먼저 통화를 시작하세요", "thinking");
    return;
  }
  ws.send(JSON.stringify({ type: "text", text }));
  ui.text.value = "";
}

ui.start.addEventListener("click", () => startCall().catch((error) => setStatus(String(error), "thinking")));
ui.hangup.addEventListener("click", hangup);
ui.send.addEventListener("click", sendText);
ui.text.addEventListener("keydown", (event) => {
  if (event.key === "Enter") sendText();
});

loadAgents().catch(() => setStatus("에이전트 목록 로드 실패", "thinking"));
