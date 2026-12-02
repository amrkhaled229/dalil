"""Split sheets into retrieval passages that never cross a section boundary.

Lines (paragraphs, list items, table rows) are packed greedily up to `max_words`; a line that is longer on its
own is split at sentence ends, and a sentence that is still too long is split by words. Every chunk is a
contiguous span of the sheet's canonical text, so it is identified by its offsets and checked by its hash.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from dalil.corpus.who import Sheet, sha256

DEFAULT_MAX_WORDS = 180  # roughly 300 subword tokens of Arabic for bge-m3 / harrier tokenisers
_SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")
_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    sheet_id: str
    section_index: int
    chunk_index: int
    heading: str
    title: str
    start: int
    end: int
    text: str

    @property
    def n_words(self) -> int:
        return len(self.text.split())

    @property
    def sha256(self) -> str:
        return sha256(self.text)

    @property
    def passage(self) -> str:
        """What retrievers index and generators read: the sheet title and section heading give the context
        that a passage cut from the middle of a section lacks."""
        header = self.title if self.heading == self.title else f"{self.title} — {self.heading}"
        return f"{header}\n{self.text}"


def chunk_id(sheet_id: str, section_index: int, chunk_index: int) -> str:
    return f"who:{sheet_id}#s{section_index}c{chunk_index}"


def _pieces(text: str, start: int, end: int, max_words: int) -> list[tuple[int, int]]:
    """Spans no longer than `max_words` covering text[start:end]: the whole line, its sentences, or words."""
    if len(text[start:end].split()) <= max_words:
        return [(start, end)]
    spans = []
    sentence_start = start
    for match in _SENTENCE_END.finditer(text, start, end):
        spans.append((sentence_start, match.start()))
        sentence_start = match.end()
    spans.append((sentence_start, end))
    out = []
    for s, e in spans:
        if len(text[s:e].split()) <= max_words:
            out.append((s, e))
            continue
        words = list(_WORD.finditer(text, s, e))
        for i in range(0, len(words), max_words):
            group = words[i : i + max_words]
            out.append((group[0].start(), group[-1].end()))
    return out


def chunk_sheet(sheet: Sheet, max_words: int = DEFAULT_MAX_WORDS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in sheet.sections:
        pieces = [p for s, e in section.lines for p in _pieces(sheet.text, s, e, max_words)]
        groups: list[list[tuple[int, int]]] = []
        words = 0
        for piece in pieces:
            n = len(sheet.text[piece[0] : piece[1]].split())
            if groups and words + n <= max_words:
                groups[-1].append(piece)
                words += n
            else:
                groups.append([piece])
                words = n
        for i, group in enumerate(groups):
            start, end = group[0][0], group[-1][1]
            chunks.append(
                Chunk(
                    chunk_id=chunk_id(sheet.sheet_id, section.index, i),
                    sheet_id=sheet.sheet_id,
                    section_index=section.index,
                    chunk_index=i,
                    heading=section.heading,
                    title=sheet.title,
                    start=start,
                    end=end,
                    text=sheet.text[start:end],
                )
            )
    return chunks
