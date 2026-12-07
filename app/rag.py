"""SOP retrieval: BM25 over markdown sections.

The knowledge base is a folder of markdown SOP documents. Each ``##`` section
becomes a chunk with a citation label, so the model can be told exactly which
document and heading a fact came from -- and so the caller can be told where
the answer came from when it matters.

Korean has no whitespace-delimited morphology, so tokens get character
bigrams added ("배송비" -> 배송, 송비). That is a blunt instrument, but it
recalls well on SOP vocabulary without a dictionary or a model.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

TOKEN = re.compile(r"[0-9a-zA-Z가-힣]+")
HANGUL = re.compile(r"[가-힣]")
STOPWORDS = {
    "그리고", "그러나", "하지만", "그래서", "있는", "있습니다", "합니다", "하는",
    "대한", "위한", "때문에", "경우", "관련", "이것", "저것", "the", "and", "for",
    "with", "that", "this", "you", "are", "was", "not", "의", "가", "이", "은",
    "는", "을", "를", "에", "에서", "와", "과", "도", "로", "으로",
}

MAX_CHUNK_CHARS = 900


@dataclass(frozen=True)
class Chunk:
    doc: str
    heading: str
    text: str
    tokens: Counter = field(compare=False, repr=False)

    @property
    def citation(self) -> str:
        return f"{self.doc} § {self.heading}" if self.heading else self.doc


def tokenize(text: str) -> list[str]:
    base = [word for word in TOKEN.findall(text.lower()) if word not in STOPWORDS]
    out: list[str] = []
    for word in base:
        out.append(word)
        if len(word) > 2 and HANGUL.search(word):
            out.extend(word[i : i + 2] for i in range(len(word) - 1))
    return out


def _parse_markdown(path: Path) -> list[tuple[str, str]]:
    """Return ``(heading, body)`` pairs for every section of a document."""
    title = path.stem
    heading = ""
    buffer: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((heading, body))

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip() or title
            continue
        if stripped.startswith("## ") or stripped.startswith("### "):
            flush()
            buffer = []
            heading = stripped.lstrip("#").strip()
            continue
        buffer.append(line)
    flush()
    return [(heading, body) for heading, body in sections] or [("", "")]


def _split_long(heading: str, body: str) -> list[tuple[str, str]]:
    if len(body) <= MAX_CHUNK_CHARS:
        return [(heading, body)]
    parts: list[tuple[str, str]] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", body):
        if current and len(current) + len(paragraph) > MAX_CHUNK_CHARS:
            parts.append((heading, current.strip()))
            current = ""
        current += paragraph + "\n\n"
    if current.strip():
        parts.append((heading, current.strip()))
    return parts


class SOPIndex:
    """An in-memory BM25 index over one agent's SOP folder."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._df: Counter = Counter()
        for chunk in chunks:
            self._df.update(set(chunk.tokens))
        self._avg_len = sum(sum(c.tokens.values()) for c in chunks) / max(1, len(chunks))

    @classmethod
    def load(cls, directory: Path | str) -> "SOPIndex":
        from .config import ROOT

        directory = Path(directory)
        if not directory.is_absolute():
            directory = ROOT / directory
        chunks: list[Chunk] = []
        if directory.is_dir():
            for path in sorted(directory.rglob("*.md")):
                doc_title = path.stem
                for heading, body in _parse_markdown(path):
                    for head, text in _split_long(heading, body):
                        chunks.append(
                            Chunk(
                                doc=doc_title,
                                heading=head,
                                text=text,
                                tokens=Counter(tokenize(f"{head}\n{text}")),
                            )
                        )
        return cls(chunks)

    def search(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        if not self.chunks or not query.strip():
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        n_docs = len(self.chunks)
        k1, b = 1.4, 0.75
        query_counts = Counter(query_tokens)
        query_set = set(query_tokens)
        scored: list[tuple[Chunk, float]] = []
        for chunk in self.chunks:
            length = sum(chunk.tokens.values()) or 1
            heading_tokens = set(tokenize(chunk.heading))
            score = 0.0
            for token, qf in query_counts.items():
                tf = chunk.tokens.get(token, 0)
                if not tf:
                    continue
                idf = math.log(1 + (n_docs - self._df[token] + 0.5) / (self._df[token] + 0.5))
                denom = tf + k1 * (1 - b + b * length / max(1e-6, self._avg_len))
                score += idf * (tf * (k1 + 1) / denom) * min(qf, 3)
                # A term in the section heading is what the section is about;
                # score it again so a short generic section cannot outrank the
                # section that actually names the topic.
                if token in heading_tokens:
                    score += 0.8 * idf * min(qf, 2)
            if score > 0 and heading_tokens & query_set:
                score *= 1.05
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda item: -item[1])
        return scored[:top_k]

    def context(self, query: str, top_k: int, max_chars: int) -> tuple[str, list[str]]:
        """Return ``(context_block, citations)`` for the LLM prompt."""
        hits = self.search(query, top_k)
        if not hits:
            return "", []
        blocks: list[str] = []
        citations: list[str] = []
        used = 0
        for chunk, _score in hits:
            block = f"[{chunk.citation}]\n{chunk.text.strip()}"
            if used + len(block) > max_chars and blocks:
                break
            blocks.append(block)
            if chunk.citation not in citations:
                citations.append(chunk.citation)
            used += len(block)
        return "\n\n---\n\n".join(blocks), citations

    def best_score(self, query: str) -> float:
        hits = self.search(query, 1)
        return hits[0][1] if hits else 0.0

    def documents(self) -> list[str]:
        seen: list[str] = []
        for chunk in self.chunks:
            if chunk.doc not in seen:
                seen.append(chunk.doc)
        return seen
