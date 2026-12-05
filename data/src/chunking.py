"""Chia văn bản Điều thành các chunk có ranh giới cấu trúc."""

import re
from dataclasses import asdict, dataclass
from typing import Any

import config

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
CLAUSE_START_RE = re.compile(r"(?:^|\s)(\d+)\.\s")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    dieu: str
    title: str
    chuong: str
    khoan: str
    part: int
    text: str
    n_chars: int
    n_tokens_est: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _split_text(text: str, max_chars: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if max_chars < 1:
        raise ValueError("Giới hạn ký tự phải lớn hơn 0.")
    if len(text) <= max_chars:
        return [text]

    sentences = [sentence.strip() for sentence in SENTENCE_RE.split(text) if sentence.strip()]
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                parts.append(current)
                current = ""
            words = sentence.split()
            word_part = ""
            for word in words:
                if len(word) > max_chars:
                    if word_part:
                        parts.append(word_part)
                        word_part = ""
                    parts.extend(word[index : index + max_chars] for index in range(0, len(word), max_chars))
                elif not word_part:
                    word_part = word
                elif len(word_part) + len(word) + 1 <= max_chars:
                    word_part += " " + word
                else:
                    parts.append(word_part)
                    word_part = word
            if word_part:
                parts.append(word_part)
        elif not current:
            current = sentence
        elif len(current) + len(sentence) + 1 <= max_chars:
            current += " " + sentence
        else:
            parts.append(current)
            current = sentence
    if current:
        parts.append(current)
    return parts


def _article_prefix(article: dict[str, Any]) -> str:
    number = article["dieu"]
    title = article.get("title", "").strip()
    return f"Điều {number}. {title}".strip()


def _article_id(number: str) -> str:
    match = re.fullmatch(r"(\d+)([a-z]?)", str(number).lower())
    return f"d{int(match.group(1)):03d}{match.group(2)}" if match else f"d{number}"


def _atoms(article: dict[str, Any], max_content_chars: int) -> list[tuple[str, str]]:
    clauses = article.get("khoan", [])
    article_text = article.get("text", "").strip()
    if not clauses:
        return [("", piece) for piece in _split_text(article_text, max_content_chars)]

    atoms: list[tuple[str, str]] = []
    first_clause = CLAUSE_START_RE.search(article_text)
    if first_clause:
        lead = article_text[: first_clause.start(1)].strip()
        atoms.extend(("", piece) for piece in _split_text(lead, max_content_chars))

    for clause in clauses:
        clause_number = str(clause.get("so", ""))
        prefix = f"{clause_number}. {clause.get('text', '').strip()}".strip()
        points = clause.get("diem", [])
        complete = prefix
        if points:
            complete += " " + " ".join(
                f"{point.get('so', '')}) {point.get('text', '').strip()}" for point in points
            )
        if len(complete) <= max_content_chars:
            atoms.append((clause_number, complete))
            continue

        if not points:
            atoms.extend(
                (clause_number, piece)
                for piece in _split_text(complete, max_content_chars)
            )
            continue

        if len(prefix) >= max_content_chars:
            atoms.extend((clause_number, piece) for piece in _split_text(prefix, max_content_chars))
            prefix = f"{clause_number}."
        point_limit = max_content_chars - len(prefix) - 2
        for point in points:
            label = f"{point.get('so', '')})"
            body_limit = max(1, point_limit - len(label) - 1)
            for piece in _split_text(str(point.get("text", "")), body_limit):
                atoms.append((clause_number, f"{prefix}\n{label} {piece}".strip()))
    return atoms


def build_chunks(articles: list[dict[str, Any]], max_chars: int) -> list[Chunk]:
    """Chia các Điều theo khoản và điểm, giữ lại văn bản trong từng mảnh."""
    if max_chars < 1:
        raise ValueError("max_chars phải lớn hơn 0.")
    chunks: list[Chunk] = []

    for article in articles:
        number = str(article["dieu"])
        header = _article_prefix(article)
        header_line = f"{header}\n"
        content_limit = max_chars - len(header_line)
        if not article.get("text", "").strip():
            continue
        if content_limit < 1:
            raise ValueError(f"Tiêu đề Điều {number} dài hơn max_chars={max_chars}.")

        atoms = _atoms(article, content_limit)
        grouped: list[tuple[str, str]] = []
        current_text = ""
        current_clause = ""
        part = 0

        def append_chunk(body: str, clause_number: str) -> None:
            nonlocal part
            part += 1
            rendered = body if part == 1 else header_line + body
            if len(rendered) > max_chars:
                raise ValueError(f"Chunk Điều {number} vượt max_chars={max_chars}.")
            prefix = _article_id(number)
            chunk_id = f"{prefix}-k{clause_number}-p{part}" if clause_number else f"{prefix}-p{part}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    dieu=number,
                    title=article.get("title", ""),
                    chuong=article.get("chuong", ""),
                    khoan=clause_number,
                    part=part,
                    text=rendered,
                    n_chars=len(rendered),
                    n_tokens_est=round(len(rendered) / config.CHARS_PER_TOKEN),
                )
            )

        for clause_number, atom in atoms:
            atom_parts = _split_text(atom, content_limit)
            for atom_part in atom_parts:
                proposed = f"{current_text}\n{atom_part}".strip() if current_text else atom_part
                if current_text and len(proposed) > content_limit:
                    append_chunk(current_text, current_clause)
                    current_text = atom_part
                    current_clause = clause_number
                else:
                    current_text = proposed
                    if not current_clause:
                        current_clause = clause_number
        if current_text:
            append_chunk(current_text, current_clause)
    return chunks
