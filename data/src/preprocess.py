"""Normalize podcast transcripts without removing speaker or turn information."""

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import config
from data.src.tokens import count_tokens

QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
)


def clean_text(text: str) -> tuple[str, int]:
    normalized = unicodedata.normalize("NFC", text).translate(QUOTE_TRANSLATION)
    normalized = "".join(
        char for char in normalized
        if char in "\n\t" or not unicodedata.category(char).startswith("C")
    )
    lines = []
    removed_lines = 0
    blank_pending = False
    for source_line in normalized.splitlines():
        line = re.sub(r"[^\S\n]+", " ", source_line).strip()
        if not line:
            if lines and not blank_pending:
                lines.append("")
                blank_pending = True
            else:
                removed_lines += 1
            continue
        lines.append(line)
        blank_pending = False
    while lines and not lines[-1]:
        lines.pop()
        removed_lines += 1
    return "\n".join(lines), removed_lines


def preprocess(
    input_path: Path = config.PROCESSED_DIR / "documents.jsonl",
    output_dir: Path = config.PROCESSED_DIR,
) -> dict[str, Any]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing documents file: {input_path}. Run data.src.load_data first.")

    documents = []
    before_chars = 0
    after_chars = 0
    removed_lines = 0
    with input_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                document = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {input_path}:{line_number}: {error}") from error
            if not isinstance(document.get("text"), str):
                raise ValueError(f"Document at line {line_number} has no transcript text.")
            before_chars += len(document["text"])
            text, removed = clean_text(document["text"])
            if not text:
                raise ValueError(f"Document {document.get('doc_id', line_number)} is empty after cleaning.")
            document["text"] = text
            document["n_chars"] = len(text)
            document["n_tokens"] = count_tokens(text)
            removed_lines += removed
            after_chars += len(text)
            documents.append(document)
    if not documents:
        raise ValueError(f"No documents were loaded from {input_path}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "documents.jsonl"
    with output_file.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, ensure_ascii=False) + "\n")
    log = {
        "document_count": len(documents),
        "characters_before": before_chars,
        "characters_after": after_chars,
        "blank_lines_removed": removed_lines,
        "normalization": [
            "Unicode NFC",
            "remove control characters except tabs and line breaks",
            "collapse horizontal whitespace",
            "normalize curly quotes and non-breaking spaces",
            "collapse repeated blank lines while preserving speaker turns",
        ],
        "source": str(input_path),
    }
    (output_dir / "preprocess_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return log


def main() -> None:
    log = preprocess()
    print(
        f"Processed {log['document_count']} episodes: {log['characters_before']} to "
        f"{log['characters_after']} characters; removed {log['blank_lines_removed']} blank lines."
    )


if __name__ == "__main__":
    main()
