"""Sentence chunking for streaming LLM output.

TTS should start on the first finished sentence, not on the full reply, so
the chunker has to be optimistic (emit early) but not wrong (never split
"3.5", "Mr.", "e.g.", or a decimal comma). It also strips the markdown the
model likes to emit, because those characters get read aloud.
"""

from __future__ import annotations

import re

TERMINATORS = "。．！？!?….\n"
SOFT_TERMINATORS = ". "
# Korean sentence endings that do not need a terminator character.
KOREAN_ENDINGS = ("다.", "요.", "죠.", "까?", "니다.", "세요.", "습니다.")

ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "e.g", "i.e",
    "etc", "no", "inc", "ltd", "co", "fig", "approx",
}

_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MARKDOWN_EMPHASIS = re.compile(r"(\*\*|__|\*|_|`|#+)")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.M)


def clean(text: str) -> str:
    """Strip markdown that should not be spoken."""
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = _MARKDOWN_EMPHASIS.sub("", text)
    text = _BULLET.sub("", text)
    return text.replace("|", " ").strip()


class SentenceChunker:
    """Incremental sentence splitter.

    Feed model deltas, get back sentences that are safe to speak. Call
    ``flush`` when the stream ends.
    """

    def __init__(self, min_chars: int = 4, max_chars: int = 220) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buffer = ""

    def feed(self, delta: str) -> list[str]:
        self._buffer += delta
        out: list[str] = []
        while True:
            sentence = self._take()
            if not sentence:
                break
            out.append(sentence)
        # A runaway paragraph: cut on a comma or space rather than wait.
        while len(self._buffer) > self.max_chars:
            cut = self._buffer.rfind(",", 0, self.max_chars)
            if cut < self.min_chars:
                cut = self._buffer.rfind(" ", 0, self.max_chars)
            if cut < self.min_chars:
                cut = self.max_chars
            piece, self._buffer = self._buffer[:cut], self._buffer[cut:]
            text = clean(piece).strip(" ,")
            if text:
                out.append(text)
        return out

    def flush(self) -> list[str]:
        text = clean(self._buffer).strip()
        self._buffer = ""
        return [text] if text else []

    def _take(self) -> str | None:
        buf = self._buffer
        for index, char in enumerate(buf):
            if char in TERMINATORS:
                candidate = buf[: index + 1]
                if len(candidate.strip()) < self.min_chars:
                    continue
                if char == "." and self._is_abbreviation(buf, index):
                    continue
                self._buffer = buf[index + 1 :].lstrip()
                text = clean(candidate).strip()
                return text or None
            if char == " " and index > 0 and buf[index - 1] == ".":
                candidate = buf[:index]
                if len(candidate.strip()) >= self.min_chars and not self._is_abbreviation(buf, index - 1):
                    self._buffer = buf[index + 1 :].lstrip()
                    text = clean(candidate).strip()
                    return text or None
        return None

    @staticmethod
    def _is_abbreviation(text: str, period_index: int) -> bool:
        start = period_index
        while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "."):
            start -= 1
        word = text[start:period_index].lower()
        if word in ABBREVIATIONS:
            return True
        # A single capital letter ("J. Smith") or a digit before the dot.
        if len(word) == 1 and word.isalpha():
            return True
        if word.isdigit():
            return True
        # "3." followed by a digit is a decimal/list, not a sentence end.
        nxt = text[period_index + 1 : period_index + 2]
        return bool(nxt and nxt.isdigit())
