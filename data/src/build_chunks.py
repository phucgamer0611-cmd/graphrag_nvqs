"""Ghi chunk chính thức và phiên bản ước lượng theo token cố định."""

import argparse
import json
from pathlib import Path
from typing import Any

import config
from data.src.chunking import Chunk, build_chunks


def build_paper_chunks(
    articles: list[dict[str, Any]],
    tokens: int = 600,
    overlap: int = 100,
) -> list[Chunk]:
    if tokens < 1 or overlap < 0 or overlap >= tokens:
        raise ValueError("Cần tokens > overlap >= 0.")
    target_chars = max(1, round(tokens * config.CHARS_PER_TOKEN))
    overlap_chars = round(overlap * config.CHARS_PER_TOKEN)
    chunks = []
    for article in articles:
        text = article.get("text", "").strip()
        if not text:
            continue
        words = text.split()
        start = 0
        part = 0
        while start < len(words):
            header = f"Điều {article['dieu']}. {article.get('title', '')}\n" if part > 0 else ""
            body_limit = max(1, target_chars - len(header))
            end = start
            body = ""
            while end < len(words):
                proposed = f"{body} {words[end]}".strip()
                if body and len(proposed) > body_limit:
                    break
                body = proposed
                end += 1
                if len(body) >= body_limit:
                    break
            if end == start:
                body = words[start]
                end += 1
            part += 1
            rendered = header + body
            part_id = f"d{int(article['dieu']):03d}-paper-p{part}"
            chunks.append(
                Chunk(
                    chunk_id=part_id,
                    dieu=str(article["dieu"]),
                    title=article.get("title", ""),
                    chuong=article.get("chuong", ""),
                    khoan="",
                    part=part,
                    text=rendered,
                    n_chars=len(rendered),
                    n_tokens_est=round(len(rendered) / config.CHARS_PER_TOKEN),
                )
            )
            if end >= len(words):
                break
            next_start = end
            retained_chars = 0
            while next_start > start and retained_chars < overlap_chars:
                next_start -= 1
                retained_chars += len(words[next_start]) + 1
            start = max(start + 1, next_start)
    return chunks


def _read_articles(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Chưa có dữ liệu Điều tại {path}. Hãy chạy python -m data.src.preprocess.")
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _write_chunks(chunks: list[Chunk], path: Path) -> None:
    with path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def build_official_chunks(
    max_chars: int | None = None,
    articles_path: Path = config.PROCESSED_DIR / "articles.jsonl",
    selection_path: Path = config.CHUNK_EVAL_DIR / "selection.json",
    output_path: Path = config.PROCESSED_DIR / "chunks.jsonl",
    paper_tokens: int | None = None,
    overlap: int = 100,
) -> list[Chunk]:
    articles = _read_articles(articles_path)
    if max_chars is None:
        if not selection_path.is_file():
            raise FileNotFoundError(
                f"Chưa có {selection_path}. Hãy chạy đánh giá chunk size hoặc truyền --max-chars."
            )
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        max_chars = int(selection["chunk_size"])
    chunks = build_chunks(articles, max_chars)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_chunks(chunks, output_path)
    if paper_tokens is not None:
        paper_chunks = build_paper_chunks(articles, paper_tokens, overlap)
        _write_chunks(paper_chunks, output_path.with_name(f"chunks_paper{paper_tokens}.jsonl"))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo chunk chính thức theo kích thước đã chọn.")
    parser.add_argument("--max-chars", type=int)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()
    chunks = build_official_chunks(args.max_chars, paper_tokens=args.tokens, overlap=args.overlap)
    average = sum(chunk.n_chars for chunk in chunks) / len(chunks) if chunks else 0
    print(f"Đã ghi {len(chunks)} chunk. Độ dài trung bình {average:.1f}, lớn nhất {max(c.n_chars for c in chunks)}.")


if __name__ == "__main__":
    main()
