"""Split source documents into token-bounded chunks with source character spans."""

import re
from dataclasses import asdict, dataclass
from typing import Any

from data.src.tokens import count_tokens, split_by_tokens

BOUNDARY_RE = re.compile(r"(?:[.!?][\"')\]]*\s+|\n+)")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    index: int
    text: str
    char_start: int
    char_end: int
    n_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _preferred_end(text: str, start: int, end: int, size_tokens: int) -> int:
    if end >= len(text):
        return end
    tolerance = max(1, round(size_tokens * 0.1))
    candidates = [
        match.end()
        for match in BOUNDARY_RE.finditer(
            text,
            max(start, end - size_tokens * 8),
            min(len(text), end + size_tokens * 2),
        )
    ]
    candidates = [
        candidate
        for candidate in candidates
        if start < candidate <= len(text)
        and abs(count_tokens(text[start:candidate]) - size_tokens) <= tolerance
    ]
    if not candidates:
        return end
    return min(candidates, key=lambda candidate: abs(count_tokens(text[start:candidate]) - size_tokens))


def chunk_document(
    doc: dict[str, Any],
    size_tokens: int,
    overlap_tokens: int,
) -> list[Chunk]:
    if size_tokens < 1:
        raise ValueError("size_tokens must be positive.")
    if overlap_tokens < 0 or overlap_tokens >= size_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < size_tokens.")
    doc_id = str(doc.get("doc_id", "")).strip()
    text = doc.get("text")
    if not doc_id or not isinstance(text, str) or not text:
        raise ValueError("Document needs non-empty doc_id and text.")

    windows = split_by_tokens(text, size_tokens, overlap_tokens)
    chunks = []
    for index, window in enumerate(windows, start=1):
        end = _preferred_end(text, window.start, window.end, size_tokens)
        chunk_text = text[window.start:end]
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}_{index:04d}",
                doc_id=doc_id,
                index=index,
                text=chunk_text,
                char_start=window.start,
                char_end=end,
                n_tokens=count_tokens(chunk_text),
            )
        )
    return chunks
