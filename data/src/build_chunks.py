"""Write normal and paper600 podcast chunk datasets."""

import argparse
import json
from pathlib import Path
from typing import Any

import config
from data.src.chunking import Chunk, chunk_document


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input file: {path}")
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def build_chunks(
    documents: list[dict[str, Any]],
    size_tokens: int,
    overlap_tokens: int,
) -> list[Chunk]:
    return [
        chunk
        for document in documents
        for chunk in chunk_document(document, size_tokens, overlap_tokens)
    ]


def _selection_size(selection_path: Path) -> int:
    if not selection_path.is_file():
        raise FileNotFoundError(f"Missing chunk size selection: {selection_path}")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    size = int(selection["chunk_size"])
    if size < 1:
        raise ValueError("Selected chunk size must be positive.")
    return size


def build_outputs(
    *,
    size_tokens: int | None = None,
    paper_tokens: int | None = None,
    overlap_tokens: int = 100,
    documents_path: Path = config.PROCESSED_DIR / "documents.jsonl",
    selection_path: Path = config.CHUNK_EVAL_DIR / "selection.json",
    output_dir: Path = config.PROCESSED_DIR,
) -> dict[str, list[Chunk]]:
    documents = read_jsonl(documents_path)
    results: dict[str, list[Chunk]] = {}
    if size_tokens is not None:
        chunks = build_chunks(documents, size_tokens, overlap_tokens)
        write_chunks(chunks, output_dir / "chunks.jsonl")
        results["chunks.jsonl"] = chunks
    elif selection_path.is_file():
        selected_size = _selection_size(selection_path)
        chunks = build_chunks(documents, selected_size, round(selected_size * 0.15))
        write_chunks(chunks, output_dir / "chunks.jsonl")
        results["chunks.jsonl"] = chunks

    if paper_tokens is not None:
        paper_chunks = build_chunks(documents, paper_tokens, overlap_tokens)
        write_chunks(paper_chunks, output_dir / f"chunks_paper{paper_tokens}.jsonl")
        results[f"chunks_paper{paper_tokens}.jsonl"] = paper_chunks
    if not results:
        raise ValueError("Provide --size, --tokens, or a valid chunk size selection.")
    return results


def _print_stats(name: str, chunks: list[Chunk]) -> None:
    lengths = [len(chunk.text) for chunk in chunks]
    average = sum(lengths) / len(lengths) if lengths else 0
    maximum = max(lengths, default=0)
    tokens = sum(chunk.n_tokens for chunk in chunks)
    print(
        f"{name}: {len(chunks)} chunks, {tokens} tokens, "
        f"average {average:.1f} chars, maximum {maximum} chars."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build normal and paper600 chunks.")
    parser.add_argument("--size", type=int, help="Override the selected normal chunk size in tokens.")
    parser.add_argument("--tokens", type=int, help="Also write a paper-sized chunk file.")
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()
    outputs = build_outputs(
        size_tokens=args.size,
        paper_tokens=args.tokens,
        overlap_tokens=args.overlap,
    )
    for name, chunks in outputs.items():
        _print_stats(name, chunks)


if __name__ == "__main__":
    main()
