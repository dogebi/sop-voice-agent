"""Turn detection from audio energy.

A small, deliberately boring VAD: it tracks a noise floor with an exponential
moving average and reports speech start/stop with hangover, so a breath or a
click does not end a sentence. It is not a neural VAD; the ASR endpointing
signal is the second opinion, and the two are combined in ``pipeline``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import audio


@dataclass
class VADEvent:
    kind: str  # "start" | "end"
    at_ms: float


@dataclass
class EnergyVAD:
    sample_rate: int = 16_000
    frame_ms: int = 20
    # Speech needs this much energy over the noise floor, and at least an
    # absolute floor, to count.
    ratio: float = 2.4
    absolute_floor: float = 0.006
    min_speech_ms: int = 140
    silence_ms: int = 600
    # Noise floor adaptation only runs while quiet.
    floor_decay: float = 0.02
    noise_floor: float = 0.0035
    _speaking: bool = field(default=False, init=False)
    _speech_ms: float = field(default=0.0, init=False)
    _quiet_ms: float = field(default=0.0, init=False)

    def feed(self, pcm: bytes) -> VADEvent | None:
        """Consume one frame and return a transition, if any."""
        level = audio.rms(pcm)
        delta = audio.duration_ms(pcm, self.sample_rate)
        threshold = max(self.absolute_floor, self.noise_floor * self.ratio)
        voiced = level >= threshold

        if not self._speaking:
            if not voiced:
                self.noise_floor = (1 - self.floor_decay) * self.noise_floor + self.floor_decay * level
                self._speech_ms = 0.0
                return None
            self._speech_ms += delta
            if self._speech_ms < self.min_speech_ms:
                return None
            self._speaking = True
            self._quiet_ms = 0.0
            return VADEvent("start", self._speech_ms)

        if voiced:
            self._quiet_ms = 0.0
            return None
        self._quiet_ms += delta
        if self._quiet_ms < self.silence_ms:
            return None
        self._speaking = False
        speech_ms = self._quiet_ms
        self._quiet_ms = 0.0
        return VADEvent("end", speech_ms)

    @property
    def speaking(self) -> bool:
        return self._speaking

    def reset(self) -> None:
        self._speaking = False
        self._speech_ms = 0.0
        self._quiet_ms = 0.0
