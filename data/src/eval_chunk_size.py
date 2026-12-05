"""Evaluate token chunk sizes against known source character spans."""

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from data.src.build_chunks import build_chunks, read_jsonl
from data.src.chunking import Chunk
from data.src.embeddings import OllamaEmbedder, cosine_similarity_matrix

DEFAULT_SIZES = [100, 200, 300, 400, 600, 800, 1200]
DEFAULT_KS = [2, 4, 6]
BOOTSTRAP_REPLICATES = 1000


def validate_questions(
    questions_path: Path,
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not questions_path.is_file():
        raise FileNotFoundError(f"Missing chunk-evaluation questions: {questions_path}")
    document_map = {str(document["doc_id"]): document for document in documents}
    questions = []
    with questions_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"question", "doc_id", "char_start", "char_end", "reviewed"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"questions.csv is missing columns: {', '.join(sorted(missing))}")
        for line_number, row in enumerate(reader, start=2):
            question = (row["question"] or "").strip()
            doc_id = (row["doc_id"] or "").strip()
            if not question or doc_id not in document_map:
                raise ValueError(f"Invalid question text or document at line {line_number}.")
            try:
                char_start = int(row["char_start"])
                char_end = int(row["char_end"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid character span at line {line_number}.") from error
            text = document_map[doc_id]["text"]
            if char_start < 0 or char_end <= char_start or char_end > len(text):
                raise ValueError(f"Character span is outside {doc_id} at line {line_number}.")
            questions.append(
                {
                    "question": question,
                    "doc_id": doc_id,
                    "char_start": char_start,
                    "char_end": char_end,
                    "reviewed": (row["reviewed"] or "").strip().lower() == "true",
                    "question_id": row.get("question_id") or str(len(questions) + 1),
                }
            )
    if not questions:
        raise ValueError("questions.csv contains no questions.")
    return questions


def _per_question_scores(
    similarities: np.ndarray,
    chunks: list[Chunk],
    questions: list[dict[str, Any]],
    k: int,
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k must be positive.")
    if similarities.shape != (len(questions), len(chunks)):
        raise ValueError("Similarity matrix does not match the question and chunk counts.")
    hits = []
    reciprocal_ranks = []
    for row_index, question in enumerate(questions):
        order = np.argsort(-similarities[row_index], kind="stable")[:k]
        matching_rank = next(
            (
                rank
                for rank, chunk_index in enumerate(order, start=1)
                if chunks[int(chunk_index)].doc_id == question["doc_id"]
                and chunks[int(chunk_index)].char_start < question["char_end"]
                and question["char_start"] < chunks[int(chunk_index)].char_end
            ),
            None,
        )
        hits.append(float(matching_rank is not None))
        reciprocal_ranks.append(1.0 / matching_rank if matching_rank else 0.0)
    return {
        "hit_rate": float(np.mean(hits)),
        "mrr": float(np.mean(reciprocal_ranks)),
        "per_question_hit": hits,
        "per_question_reciprocal_rank": reciprocal_ranks,
    }


def bootstrap_confidence_interval(
    values: list[float] | np.ndarray,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = 42,
) -> tuple[float, float]:
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("Cannot bootstrap an empty sample.")
    if replicates < 1:
        raise ValueError("replicates must be positive.")
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, data.size, size=(replicates, data.size))
    low, high = np.percentile(data[indexes].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def select_chunk_size(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    candidates = sorted(
        (row for row in rows if int(row["k"]) == k),
        key=lambda row: int(row["chunk_size"]),
    )
    if not candidates:
        raise ValueError(f"No evaluation results for k={k}.")
    max_hit = max(float(row["hit_rate"]) for row in candidates)
    max_mrr = max(float(row["mrr"]) for row in candidates)
    both_best = [
        row
        for row in candidates
        if math.isclose(float(row["hit_rate"]), max_hit)
        and math.isclose(float(row["mrr"]), max_mrr)
    ]
    fallback = not bool(both_best)
    eligible = both_best
    if not eligible:
        best_mrr = next(
            row for row in candidates if math.isclose(float(row["mrr"]), max_mrr)
        )
        max_mrr_low = float(best_mrr.get("mrr_ci_low", max_mrr))
        max_mrr_high = float(best_mrr.get("mrr_ci_high", max_mrr))
        eligible = [
            row
            for row in candidates
            if math.isclose(float(row["hit_rate"]), max_hit)
            and max_mrr_low <= float(row["mrr"]) <= max_mrr_high
        ]
    if not eligible:
        raise ValueError(
            "No chunk size has maximum Hit@k and MRR within the confidence interval "
            "of the maximum MRR."
        )
    chosen = min(eligible, key=lambda row: int(row["chunk_size"]))
    return {
        "chunk_size": int(chosen["chunk_size"]),
        "hit_rate": float(chosen["hit_rate"]),
        "mrr": float(chosen["mrr"]),
        "fallback_used": fallback,
    }


def _plot_results(rows: list[dict[str, Any]], output_dir: Path, selected_size: int, k: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric, label in (("hit_rate", "Hit@k"), ("mrr", "MRR@k")):
        selected = sorted(
            (row for row in rows if int(row["k"]) == k),
            key=lambda row: int(row["chunk_size"]),
        )
        sizes = [int(row["chunk_size"]) for row in selected]
        values = [float(row[metric]) for row in selected]
        low = [float(row[f"{metric}_ci_low"]) for row in selected]
        high = [float(row[f"{metric}_ci_high"]) for row in selected]
        plt.figure(figsize=(8, 4))
        plt.plot(sizes, values, marker="o", color="#386cb0")
        plt.fill_between(sizes, low, high, color="#386cb0", alpha=0.2)
        plt.axvline(selected_size, color="#f0027f", linestyle="--", label="Selected")
        plt.xlabel("Chunk size (tokens)")
        plt.ylabel(label)
        plt.ylim(0, 1)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"{metric}.png", dpi=150)
        plt.close()


def run_evaluation(
    questions_path: Path = config.CHUNK_EVAL_DIR / "questions.csv",
    sizes: list[int] | None = None,
    k: int = 4,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    embedder: Any | None = None,
    output_dir: Path = config.CHUNK_EVAL_DIR,
    documents_path: Path = config.PROCESSED_DIR / "documents.jsonl",
) -> dict[str, Any]:
    documents = read_jsonl(documents_path)
    questions = validate_questions(questions_path, documents)
    chunk_sizes = sizes or DEFAULT_SIZES
    if not chunk_sizes or any(size < 1 for size in chunk_sizes):
        raise ValueError("Chunk sizes must be positive integers.")
    if k < 1:
        raise ValueError("k must be positive.")
    ks = sorted(set(DEFAULT_KS + [k]))
    vector_model = embedder or OllamaEmbedder()
    query_vectors = vector_model.embed([question["question"] for question in questions])
    rows = []
    detailed: dict[tuple[int, int], dict[str, Any]] = {}
    for chunk_size in chunk_sizes:
        started = time.perf_counter()
        chunks = build_chunks(documents, chunk_size, round(chunk_size * 0.15))
        document_vectors = vector_model.embed([chunk.text for chunk in chunks])
        similarities = cosine_similarity_matrix(query_vectors, document_vectors)
        seconds = time.perf_counter() - started
        for metric_k in ks:
            metrics = _per_question_scores(similarities, chunks, questions, metric_k)
            hit_ci = bootstrap_confidence_interval(
                metrics["per_question_hit"],
                bootstrap_replicates,
                seed=42 + chunk_size + metric_k,
            )
            mrr_ci = bootstrap_confidence_interval(
                metrics["per_question_reciprocal_rank"],
                bootstrap_replicates,
                seed=84 + chunk_size + metric_k,
            )
            rows.append(
                {
                    "chunk_size": chunk_size,
                    "k": metric_k,
                    "hit_rate": metrics["hit_rate"],
                    "hit_rate_ci_low": hit_ci[0],
                    "hit_rate_ci_high": hit_ci[1],
                    "mrr": metrics["mrr"],
                    "mrr_ci_low": mrr_ci[0],
                    "mrr_ci_high": mrr_ci[1],
                    "chunk_count": len(chunks),
                    "average_chars": float(np.mean([len(chunk.text) for chunk in chunks])),
                    "max_chars": max((len(chunk.text) for chunk in chunks), default=0),
                    "index_seconds": seconds,
                }
            )
            detailed[(chunk_size, metric_k)] = metrics
        print(
            f"Evaluated {chunk_size} tokens: {len(chunks)} chunks, "
            f"embedding calls so far {vector_model.calls}."
        )

    selection = select_chunk_size(rows, k)
    chosen_size = selection["chunk_size"]
    chosen_metrics = detailed[(chosen_size, k)]
    equivalent_sizes = []
    for other_size in chunk_sizes:
        other = detailed[(other_size, k)]
        for metric, seed in (
            ("per_question_hit", 1000 + other_size),
            ("per_question_reciprocal_rank", 2000 + other_size),
        ):
            differences = np.asarray(other[metric]) - np.asarray(chosen_metrics[metric])
            low, high = bootstrap_confidence_interval(
                differences, bootstrap_replicates, seed=seed
            )
            if low > 0 or high < 0:
                break
        else:
            equivalent_sizes.append(int(other_size))

    reviewed_count = sum(question["reviewed"] for question in questions)
    selection_row = next(
        row for row in rows if int(row["chunk_size"]) == chosen_size and int(row["k"]) == k
    )
    if selection["fallback_used"]:
        rationale = (
            f"Chunk size {chosen_size} tokens has the highest Hit@{k}; its MRR@{k} "
            "falls within the 95% confidence interval for the highest MRR."
        )
    else:
        rationale = (
            f"Chunk size {chosen_size} tokens is the smallest size tied for the highest "
            f"Hit@{k} and MRR@{k}."
        )
    result = {
        **selection,
        "chunk_size_unit": "tokens",
        "k": k,
        "rationale": rationale,
        "equivalent_sizes": sorted(set(equivalent_sizes)),
        "hit_rate_ci_95": [selection_row["hit_rate_ci_low"], selection_row["hit_rate_ci_high"]],
        "mrr_ci_95": [selection_row["mrr_ci_low"], selection_row["mrr_ci_high"]],
        "question_count": len(questions),
        "reviewed_count": reviewed_count,
        "reviewed_ratio": reviewed_count / len(questions),
        "reviewed": False,
        "review_note": "Questions were automatically filtered and have not been human-reviewed.",
        "bootstrap_replicates": bootstrap_replicates,
        "confidence_note": "Sizes are equivalent when paired 95% bootstrap intervals include zero for both metrics.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "chunk_size", "k", "hit_rate", "hit_rate_ci_low", "hit_rate_ci_high",
        "mrr", "mrr_ci_low", "mrr_ci_high", "chunk_count", "average_chars",
        "max_chars", "index_seconds",
    ]
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "selection.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _plot_results(rows, output_dir / "figures", chosen_size, k)
    return result


def _parse_sizes(value: str) -> list[int]:
    try:
        sizes = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Sizes must be comma-separated integers.") from error
    if not sizes or any(size < 1 for size in sizes):
        raise argparse.ArgumentTypeError("Provide positive chunk sizes.")
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate token chunk sizes.")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--sizes", type=_parse_sizes, default=DEFAULT_SIZES)
    parser.add_argument("--questions", type=Path, default=config.CHUNK_EVAL_DIR / "questions.csv")
    args = parser.parse_args()
    result = run_evaluation(args.questions, args.sizes, args.k)
    print(result["rationale"])
    print(
        f"Automatically filtered questions: {result['question_count']}; "
        f"human-reviewed: {result['reviewed_count']}."
    )


if __name__ == "__main__":
    main()
