"""End-to-end smoke test against a running server.

    python scripts/smoke_call.py --url ws://127.0.0.1:8000 --agent support-ko --text "반품 배송비는 얼마인가요?"

Sends one typed utterance, waits for the turn to finish, and reports the
events plus the audio it received (written to ``smoke.wav`` unless --no-wav).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import wave

import websockets


async def run(url: str, agent: str, text: str, write_wav: bool) -> int:
    uri = f"{url}/ws/call?agent_id={agent}"
    started = time.monotonic()
    audio = bytearray()
    sample_rate = 24_000
    events: list[str] = []

    async with websockets.connect(uri, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        sample_rate = ready["voice"]["sample_rate"]
        print(f"ready: llm={ready['llm']['model']} tts={ready['voice']['tts_model']}")
        await ws.send(json.dumps({"type": "text", "text": text}))

        while True:
            try:
                message = await asyncio.wait_for(ws.recv(), timeout=30)
            except asyncio.TimeoutError:
                print("timeout waiting for turn_end")
                return 1
            if isinstance(message, bytes):
                audio.extend(message)
                continue
            event = json.loads(message)
            kind = event.get("type")
            events.append(kind)
            if kind == "transcript" and event.get("final"):
                print(f"user: {event['text']}")
            elif kind == "assistant_sentence":
                print(f"agent: {event['text']}")
            elif kind == "sources":
                print(f"  cites: {', '.join(event['items'])}")
            elif kind == "metrics":
                print(f"  metrics: {event}")
            elif kind == "turn_end":
                break

    elapsed = time.monotonic() - started
    seconds = len(audio) / 2 / sample_rate
    print(f"audio: {len(audio)} bytes ({seconds:.2f}s) in {elapsed:.2f}s; events={events}")
    if write_wav and audio:
        with wave.open("smoke.wav", "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(bytes(audio))
        print("wrote smoke.wav")
    return 0 if audio and "turn_end" in events else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:8000")
    parser.add_argument("--agent", default="support-ko")
    parser.add_argument("--text", default="반품 배송비는 얼마인가요?")
    parser.add_argument("--no-wav", action="store_true")
    args = parser.parse_args()
    raise SystemExit(
        asyncio.run(run(args.url.rstrip("/"), args.agent, args.text, not args.no_wav))
    )


if __name__ == "__main__":
    main()
