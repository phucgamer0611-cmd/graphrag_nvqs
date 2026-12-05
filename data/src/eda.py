"""Exploratory statistics and figures for selected podcast transcripts."""

import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from data.src.build_chunks import read_jsonl
from data.src.tokens import count_tokens

WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
SPEAKER_RE = re.compile(r"^\s*[^:\n]{1,60}:\s+\S", re.MULTILINE)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "here",
    "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "may",
    "might", "more", "most", "my", "no", "not", "of", "on", "or", "our", "out",
    "she", "should", "so", "some", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "too", "us", "was", "we",
    "were", "what", "when", "where", "which", "who", "will", "with", "would", "you",
    "your",
}


def calculate_stats(documents: list[dict[str, Any]]) -> dict[str, Any]:
    if not documents:
        raise ValueError("No podcast documents to analyze.")
    lengths = [len(document["text"]) for document in documents]
    token_counts = [count_tokens(document["text"]) for document in documents]
    word_counts = [len(WORD_RE.findall(document["text"])) for document in documents]
    speaker_turn_counts = [len(SPEAKER_RE.findall(document["text"])) for document in documents]
    all_words = [
        word.lower()
        for document in documents
        for word in WORD_RE.findall(document["text"])
        if word.lower() not in STOPWORDS and len(word) > 2
    ]
    bigrams = [f"{left} {right}" for left, right in zip(all_words, all_words[1:])]
    frequencies = Counter(all_words)
    frequencies.update(bigrams)
    episode_rows = [
        {
            "doc_id": document["doc_id"],
            "title": document["title"],
            "n_chars": len(document["text"]),
            "n_words": len(WORD_RE.findall(document["text"])),
            "n_tokens": count_tokens(document["text"]),
            "speaker_turns": len(SPEAKER_RE.findall(document["text"])),
        }
        for document in documents
    ]
    all_text = "\n".join(document["text"] for document in documents)
    controls = sum(
        unicodedata.category(char).startswith("C") and not char.isspace()
        for char in all_text
    )
    return {
        "document_count": len(documents),
        "total_chars": sum(lengths),
        "total_words": sum(word_counts),
        "total_tokens": sum(token_counts),
        "speaker_turns": sum(speaker_turn_counts),
        "length_chars": {
            "min": min(lengths),
            "median": float(np.median(lengths)),
            "p90": float(np.percentile(lengths, 90)),
            "max": max(lengths),
        },
        "episodes": episode_rows,
        "top_terms": [
            {"term": term, "count": count}
            for term, count in frequencies.most_common(30)
        ],
        "control_characters": controls,
    }


def render_report(stats: dict[str, Any]) -> str:
    lines = [
        "# Podcast corpus EDA",
        "",
        "## Corpus overview",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Episodes | {stats['document_count']} |",
        f"| Characters | {stats['total_chars']:,} |",
        f"| Words | {stats['total_words']:,} |",
        f"| cl100k_base tokens | {stats['total_tokens']:,} |",
        f"| Recognized speaker turns | {stats['speaker_turns']:,} |",
        "",
        "## Episode statistics",
        "",
        "| Episode | Title | Characters | Words | Tokens | Speaker turns |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {row['doc_id']} | {row['title']} | {row['n_chars']:,} | "
        f"{row['n_words']:,} | {row['n_tokens']:,} | {row['speaker_turns']:,} |"
        for row in stats["episodes"]
    )
    lines.extend(
        [
            "",
            "## Length distribution",
            "",
            f"Characters per episode range from {stats['length_chars']['min']:,} "
            f"to {stats['length_chars']['max']:,}; median "
            f"{stats['length_chars']['median']:,.1f}, p90 {stats['length_chars']['p90']:,.1f}.",
            "",
            "## Frequent terms",
            "",
            "| Term | Count |",
            "| --- | ---: |",
        ]
    )
    lines.extend(f"| {item['term']} | {item['count']} |" for item in stats["top_terms"])
    lines.extend(["", f"Non-whitespace control characters after cleaning: {stats['control_characters']}.", ""])
    return "\n".join(lines)


def _write_figures(stats: dict[str, Any], figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    rows = stats["episodes"]
    for field, filename, label, color in (
        ("n_chars", "episode_lengths.png", "Characters per episode", "#386cb0"),
        ("n_tokens", "episode_tokens.png", "Tokens per episode", "#7fc97f"),
        ("speaker_turns", "speaker_turns.png", "Recognized speaker turns", "#fdc086"),
    ):
        plt.figure(figsize=(9, 4))
        plt.bar([row["doc_id"] for row in rows], [row[field] for row in rows], color=color)
        plt.xlabel("Episode")
        plt.ylabel(label)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir / filename, dpi=150)
        plt.close()


def run_eda(
    documents_path: Path = config.PROCESSED_DIR / "documents.jsonl",
    output_dir: Path = config.EDA_DIR,
) -> dict[str, Any]:
    documents = read_jsonl(documents_path)
    stats = calculate_stats(documents)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(stats["episodes"][0]))
        writer.writeheader()
        writer.writerows(stats["episodes"])
    (output_dir / "eda_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "eda_report.md").write_text(render_report(stats), encoding="utf-8")
    _write_figures(stats, output_dir / "figures")
    return stats


def main() -> None:
    stats = run_eda()
    print(
        f"EDA: {stats['document_count']} episodes, {stats['total_words']} words, "
        f"{stats['total_tokens']} tokens; report saved to {config.EDA_DIR}."
    )


if __name__ == "__main__":
    main()
