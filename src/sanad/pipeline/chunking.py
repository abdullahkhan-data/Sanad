"""Arabic-aware chunking.

Arabic sentences end with ``.``, ``!``, the Arabic question mark ``؟`` or semicolon ``؛``; long
sentences are often chained with the Arabic comma ``،``. :class:`SentenceChunker` packs whole
sentences into chunks up to ``max_chars`` with ``overlap`` sentences repeated between neighbours,
and only splits inside a sentence (at ``،`` then at spaces) when one sentence is longer than a
chunk. :class:`HeaderChunker` first splits Markdown-style documents at headings and prefixes each
chunk with its heading path, so retrieval sees the section context.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from sanad.data.schema import Passage

__all__ = [
    "Chunker",
    "ChunkerConfig",
    "HeaderChunker",
    "SentenceChunker",
    "chunk_corpus",
    "make_chunker",
    "split_sentences",
]

_SENTENCE_RE = re.compile(r"[^.!؟?؛\n]+(?:[.!؟?؛]+|\n|$)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def split_sentences(text: str) -> list[str]:
    """Split on Arabic and Latin sentence terminators and newlines, keeping the terminator."""
    return [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]


def _hard_split(sentence: str, max_chars: int) -> list[str]:
    """Split an over-long sentence at Arabic commas, then at spaces, then by characters."""
    pieces: list[str] = []
    current = ""
    for part in re.split(r"(?<=[،,])\s+|\s+", sentence):
        candidate = f"{current} {part}".strip()
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            pieces.append(current)
        rest = part
        while len(rest) > max_chars:
            pieces.append(rest[:max_chars])
            rest = rest[max_chars:]
        current = rest
    if current:
        pieces.append(current)
    return pieces


class ChunkerConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["sentence", "header", "none"] = "sentence"
    max_chars: int = Field(default=800, ge=50)
    overlap: int = Field(default=1, ge=0, le=5)
    """Number of trailing sentences repeated at the start of the next chunk."""


class Chunker(Protocol):
    def chunk(self, passage: Passage) -> list[Passage]: ...


class SentenceChunker:
    def __init__(self, max_chars: int = 800, overlap: int = 1) -> None:
        self.max_chars = max_chars
        self.overlap = overlap

    def _pack(self, sentences: Sequence[str]) -> list[str]:
        units: list[str] = []
        for sentence in sentences:
            units.extend(_hard_split(sentence, self.max_chars))
        chunks: list[str] = []
        window: list[str] = []
        fresh = 0  # units in the window that have not appeared in an earlier chunk
        for unit in units:
            if window and len(" ".join([*window, unit])) > self.max_chars:
                chunks.append(" ".join(window))
                window = window[-self.overlap :] if self.overlap else []
                while window and len(" ".join([*window, unit])) > self.max_chars:
                    window.pop(0)
                fresh = 0
            window.append(unit)
            fresh += 1
        if window and fresh:
            chunks.append(" ".join(window))
        return chunks

    def chunk_text(self, text: str) -> list[str]:
        return self._pack(split_sentences(text))

    def chunk(self, passage: Passage) -> list[Passage]:
        texts = self.chunk_text(passage.text)
        if len(texts) <= 1:
            return [passage]
        return [
            Passage(id=f"{passage.id}#c{i}", text=t, title=passage.title)
            for i, t in enumerate(texts)
        ]


class HeaderChunker:
    """Split at Markdown headings, then sentence-chunk each section with its heading path."""

    def __init__(self, max_chars: int = 800, overlap: int = 1) -> None:
        self.sentences = SentenceChunker(max_chars, overlap)

    @staticmethod
    def sections(text: str) -> list[tuple[str, str]]:
        """Return ``(heading path, body)`` pairs; text before the first heading has path ``""``."""
        path: list[tuple[int, str]] = []
        out: list[tuple[str, list[str]]] = [("", [])]
        for line in text.splitlines():
            match = _HEADING_RE.match(line)
            if match:
                level = len(match.group(1))
                path = [(lvl, title) for lvl, title in path if lvl < level]
                path.append((level, match.group(2)))
                out.append((" > ".join(title for _, title in path), []))
            else:
                out[-1][1].append(line)
        return [
            (heading, "\n".join(body).strip()) for heading, body in out if "".join(body).strip()
        ]

    def chunk(self, passage: Passage) -> list[Passage]:
        chunks: list[Passage] = []
        for s, (heading, body) in enumerate(self.sections(passage.text)):
            for c, text in enumerate(self.sentences.chunk_text(body)):
                title = " > ".join(t for t in (passage.title, heading) if t)
                chunks.append(Passage(id=f"{passage.id}#s{s}c{c}", text=text, title=title))
        return chunks or [passage]


def make_chunker(config: ChunkerConfig) -> Chunker | None:
    if config.kind == "none":
        return None
    if config.kind == "header":
        return HeaderChunker(config.max_chars, config.overlap)
    return SentenceChunker(config.max_chars, config.overlap)


def chunk_corpus(
    passages: Iterable[Passage], chunker: Chunker | None
) -> tuple[list[Passage], dict[str, str]]:
    """Chunk every passage; return the chunks and a chunk-id -> source-passage-id map."""
    chunks: list[Passage] = []
    parent: dict[str, str] = {}
    for passage in passages:
        for chunk in chunker.chunk(passage) if chunker else [passage]:
            chunks.append(chunk)
            parent[chunk.id] = passage.id
    return chunks, parent
