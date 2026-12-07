from app import audio
from app.vad import EnergyVAD


def _loud(ms: int = 100, sample_rate: int = 16_000) -> bytes:
    import struct

    return b"".join(struct.pack("<h", 9000) for _ in range(int(sample_rate * ms / 1000)))


def test_silence_is_ignored() -> None:
    vad = EnergyVAD()
    for _ in range(10):
        assert vad.feed(audio.silence(16_000, 100)) is None
    assert not vad.speaking


def test_speech_start_needs_minimum_duration() -> None:
    vad = EnergyVAD()
    assert vad.feed(_loud(100)) is None  # 100 ms < 140 ms
    event = vad.feed(_loud(100))
    assert event is not None and event.kind == "start"
    assert vad.speaking


def test_speech_end_after_hangover() -> None:
    vad = EnergyVAD(silence_ms=300)
    vad.feed(_loud(100))
    vad.feed(_loud(100))
    assert vad.speaking
    assert vad.feed(audio.silence(16_000, 100)) is None
    assert vad.feed(audio.silence(16_000, 100)) is None
    event = vad.feed(audio.silence(16_000, 200))
    assert event is not None and event.kind == "end"
    assert not vad.speaking


def test_noise_floor_does_not_trigger() -> None:
    vad = EnergyVAD(absolute_floor=0.02)
    for _ in range(20):
        assert vad.feed(audio.silence(16_000, 100)) is None
