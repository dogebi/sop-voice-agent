import struct

from app import audio


def _tone(frames: int, rate: int = 16_000) -> bytes:
    return b"".join(struct.pack("<h", 8000) for _ in range(frames))


def test_frame_bytes() -> None:
    assert audio.frame_bytes(16_000, 100) == 3_200
    assert audio.frame_bytes(24_000, 20) == 960


def test_rms_of_silence_is_zero() -> None:
    assert audio.rms(audio.silence(16_000, 100)) == 0.0


def test_rms_of_tone() -> None:
    level = audio.rms(_tone(1600))
    assert 0.2 < level < 0.3


def test_resample_length() -> None:
    pcm = _tone(1600)  # 100 ms at 16 kHz
    out = audio.resample(pcm, 16_000, 24_000)
    assert len(out) // 2 == 2400
    assert len(audio.resample(pcm, 16_000, 16_000)) == len(pcm)


def test_resample_preserves_peak() -> None:
    pcm = _tone(320)
    out = audio.resample(pcm, 16_000, 24_000)
    assert audio.peak(out) > 0.2


def test_wav_header() -> None:
    wav = audio.to_wav(audio.silence(16_000, 50), 16_000)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"
    assert len(wav) > 44


def test_duration_ms() -> None:
    assert audio.duration_ms(audio.silence(16_000, 100), 16_000) == 100.0
