"""PCM helpers: energy, resampling, WAV framing.

Everything on the wire is 16-bit little-endian mono PCM: 16 kHz from the
browser into ASR, 24 kHz from Fish TTS back to the browser.
"""

from __future__ import annotations

import io
import math
import wave
from array import array

SAMPLE_WIDTH = 2


def frame_bytes(sample_rate: int, ms: int) -> int:
    """Bytes in ``ms`` milliseconds of 16-bit mono audio."""
    return int(sample_rate * ms / 1000) * SAMPLE_WIDTH


def duration_ms(pcm: bytes, sample_rate: int) -> float:
    return 1000.0 * (len(pcm) / SAMPLE_WIDTH) / sample_rate


def rms(pcm: bytes) -> float:
    """Root-mean-square of 16-bit PCM, normalised to 0..1."""
    if len(pcm) < SAMPLE_WIDTH:
        return 0.0
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - (len(pcm) % SAMPLE_WIDTH)])
    if not samples:
        return 0.0
    total = sum(s * s for s in samples)
    return math.sqrt(total / len(samples)) / 32768.0


def peak(pcm: bytes) -> float:
    if len(pcm) < SAMPLE_WIDTH:
        return 0.0
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - (len(pcm) % SAMPLE_WIDTH)])
    return (max(abs(s) for s in samples) / 32768.0) if samples else 0.0


def resample(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-interpolation resampler for mono s16le audio.

    Good enough for voice: the browser captures at 48 kHz, ASR wants 16 kHz,
    TTS emits 24 kHz. Quality is not the bottleneck at these ratios.
    """
    if src_rate == dst_rate or not pcm:
        return pcm
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - (len(pcm) % SAMPLE_WIDTH)])
    n_src = len(samples)
    if n_src == 0:
        return b""
    n_dst = max(1, int(round(n_src * dst_rate / src_rate)))
    step = (n_src - 1) / max(1, n_dst - 1) if n_dst > 1 else 0.0
    out = array("h", bytes(0))
    last = n_src - 1
    for i in range(n_dst):
        pos = i * step
        left = int(pos)
        right = min(left + 1, last)
        frac = pos - left
        value = samples[left] * (1.0 - frac) + samples[right] * frac
        out.append(max(-32768, min(32767, int(value))))
    return out.tobytes()


def to_wav(pcm: bytes, sample_rate: int) -> bytes:
    """Wrap raw PCM in a RIFF/WAV container (used for REST ASR fallbacks)."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return buffer.getvalue()


def silence(sample_rate: int, ms: int) -> bytes:
    return b"\x00\x00" * int(sample_rate * ms / 1000)


def gain(pcm: bytes, factor: float) -> bytes:
    if factor == 1.0:
        return pcm
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - (len(pcm) % SAMPLE_WIDTH)])
    out = array("h", (max(-32768, min(32767, int(s * factor))) for s in samples))
    return out.tobytes()
