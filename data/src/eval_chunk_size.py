"""Đánh giá các kích thước chunk bằng Hit rate, MRR và bootstrap."""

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
import pandas as pd

import config
from data.src.chunking import Chunk, build_chunks
from data.src.embeddings import OllamaEmbedder, cosine_similarity_matrix

DEFAULT_SIZES = [200, 250, 300, 350, 400, 500, 600, 800, 1000, 1250, 1500, 1800, 2200, 3000]
DEFAULT_KS = [2, 4, 6]
BOOTSTRAP_REPLICATES = 2000


def _article_id(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip().lower()


def validate_questions(
    questions_path: Path, article_ids: set[str]
) -> list[dict[str, str]]:
    if not questions_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy câu hỏi kiểm tra: {questions_path}. "
            "Hãy cung cấp questions.csv có cột question và article_id."
        )
    frame = pd.read_csv(questions_path)
    required = {"question", "article_id"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"questions.csv thiếu cột bắt buộc: {', '.join(sorted(missing_columns))}")
    if frame.empty:
        raise ValueError(f"Không có câu hỏi trong {questions_path}.")
    normalized_ids = frame["article_id"].map(_article_id)
    missing_ids = sorted(set(normalized_ids) - article_ids)
    if missing_ids:
        raise ValueError(f"questions.csv tham chiếu Điều không tồn tại: {', '.join(missing_ids)}")
    if frame["question"].isna().any() or frame["question"].astype(str).str.strip().eq("").any():
        raise ValueError("questions.csv có câu hỏi rỗng.")
    records = []
    for index, row in frame.iterrows():
        record = {"question": str(row["question"]).strip(), "article_id": _article_id(row["article_id"])}
        if "loai" in frame.columns and not pd.isna(row["loai"]):
            record["loai"] = str(row["loai"]).strip()
        record["question_id"] = str(index + 1)
        records.append(record)
    return records


def per_question_scores(
    ranked_article_ids: list[list[str]], expected_article_ids: list[str], k: int
) -> tuple[list[float], list[float], list[str]]:
    if k < 1:
        raise ValueError("k phải lớn hơn 0.")
    if len(ranked_article_ids) != len(expected_article_ids):
        raise ValueError("Số danh sách xếp hạng không khớp số câu hỏi.")
    hits: list[float] = []
    reciprocal_ranks: list[float] = []
    misses: list[str] = []
    for ranked, expected in zip(ranked_article_ids, expected_article_ids):
        rank = next((position for position, article in enumerate(ranked[:k], 1) if article == expected), None)
        hits.append(float(rank is not None))
        reciprocal_ranks.append(1.0 / rank if rank is not None else 0.0)
        if rank is None:
            misses.append(expected)
    return hits, reciprocal_ranks, misses


def hit_rate_and_mrr(
    ranked_article_ids: list[list[str]], expected_article_ids: list[str], k: int
) -> dict[str, Any]:
    hits, reciprocal_ranks, misses = per_question_scores(ranked_article_ids, expected_article_ids, k)
    return {
        "hit_rate": float(np.mean(hits)),
        "mrr": float(np.mean(reciprocal_ranks)),
        "missed_article_ids": sorted(set(misses)),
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
        raise ValueError("Không thể bootstrap danh sách rỗng.")
    if replicates < 1:
        raise ValueError("Số lần bootstrap phải lớn hơn 0.")
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, data.size, size=(replicates, data.size))
    means = data[indexes].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def select_chunk_size(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    candidates = [row for row in rows if int(row["k"]) == k]
    if not candidates:
        raise ValueError(f"Không có kết quả cho k={k}.")
    max_hit = max(float(row["hit_rate"]) for row in candidates)
    hit_best = [row for row in candidates if math.isclose(float(row["hit_rate"]), max_hit, abs_tol=1e-9)]
    max_mrr = max(float(row["mrr"]) for row in hit_best)
    best = [
        row
        for row in hit_best
        if math.isclose(float(row["mrr"]), max_mrr, abs_tol=1e-9)
    ]
    fallback = not best
    chosen = min(
        best or candidates,
        key=lambda row: (
            -float(row["hit_rate"]),
            -float(row["mrr"]),
            int(row["chunk_size"]),
        ),
    )
    return {
        "chunk_size": int(chosen["chunk_size"]),
        "hit_rate": float(chosen["hit_rate"]),
        "mrr": float(chosen["mrr"]),
        "fallback_used": fallback,
    }


def _rank_chunks(similarities: np.ndarray, chunks: list[Chunk]) -> list[list[str]]:
    if similarities.shape[1] != len(chunks):
        raise ValueError("Số cột điểm tương đồng không khớp số chunk.")
    article_ids = [chunk.dieu.lower() for chunk in chunks]
    rankings = []
    for scores in similarities:
        order = np.argsort(-scores, kind="stable")
        rankings.append([article_ids[int(index)] for index in order])
    return rankings


def _plot_results(rows: list[dict[str, Any]], output_dir: Path, selected_size: int, k: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric, label in (("hit_rate", "Hit rate"), ("mrr", "MRR")):
        selected = sorted((row for row in rows if int(row["k"]) == k), key=lambda row: int(row["chunk_size"]))
        sizes = [int(row["chunk_size"]) for row in selected]
        values = [float(row[metric]) for row in selected]
        lows = [float(row[f"{metric}_ci_low"]) for row in selected]
        highs = [float(row[f"{metric}_ci_high"]) for row in selected]
        plt.figure(figsize=(8, 4))
        plt.plot(sizes, values, marker="o", color="#386cb0")
        plt.fill_between(sizes, lows, highs, color="#386cb0", alpha=0.2, label="95% confidence interval")
        plt.axvline(selected_size, color="#f0027f", linestyle="--", label="Selected chunk size")
        plt.xlabel("Chunk size (characters)")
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
) -> dict[str, Any]:
    articles_path = config.PROCESSED_DIR / "articles.jsonl"
    if not articles_path.is_file():
        raise FileNotFoundError(
            f"Chưa có {articles_path}. Hãy chạy python -m data.src.preprocess trước."
        )
    with articles_path.open(encoding="utf-8") as file:
        articles = [json.loads(line) for line in file if line.strip()]
    questions = validate_questions(questions_path, {str(item["dieu"]).lower() for item in articles})
    if len(questions) < 40:
        print(f"Cảnh báo: chỉ có {len(questions)} câu, ít hơn 40, kết quả chọn chunk size chưa đủ tin cậy.")
    chunk_sizes = sizes or DEFAULT_SIZES
    if not chunk_sizes or any(size < 1 for size in chunk_sizes):
        raise ValueError("Danh sách chunk size phải có các số nguyên dương.")
    ks = sorted(set(DEFAULT_KS + [k]))
    vector_model = embedder or OllamaEmbedder()
    query_vectors = vector_model.embed([item["question"] for item in questions])
    expected_ids = [item["article_id"] for item in questions]
    detailed: dict[tuple[int, int], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for chunk_size in chunk_sizes:
        started = time.perf_counter()
        chunks = build_chunks(articles, chunk_size)
        document_vectors = vector_model.embed([chunk.text for chunk in chunks])
        index_seconds = time.perf_counter() - started
        ranked = _rank_chunks(cosine_similarity_matrix(query_vectors, document_vectors), chunks)
        for metric_k in ks:
            metrics = hit_rate_and_mrr(ranked, expected_ids, metric_k)
            hit_ci = bootstrap_confidence_interval(
                metrics["per_question_hit"], bootstrap_replicates, seed=42 + chunk_size + metric_k
            )
            mrr_ci = bootstrap_confidence_interval(
                metrics["per_question_reciprocal_rank"], bootstrap_replicates, seed=84 + chunk_size + metric_k
            )
            row = {
                "chunk_size": chunk_size,
                "k": metric_k,
                "hit_rate": metrics["hit_rate"],
                "hit_rate_ci_low": hit_ci[0],
                "hit_rate_ci_high": hit_ci[1],
                "mrr": metrics["mrr"],
                "mrr_ci_low": mrr_ci[0],
                "mrr_ci_high": mrr_ci[1],
                "chunk_count": len(chunks),
                "average_chars": float(np.mean([chunk.n_chars for chunk in chunks])) if chunks else 0.0,
                "max_chars": max((chunk.n_chars for chunk in chunks), default=0),
                "index_seconds": index_seconds,
                "missed_article_ids": metrics["missed_article_ids"],
            }
            rows.append(row)
            detailed[(chunk_size, metric_k)] = metrics

    selection = select_chunk_size(rows, k)
    chosen_size = selection["chunk_size"]
    chosen_metrics = detailed[(chosen_size, k)]
    equivalent_sizes = []
    for other_size in chunk_sizes:
        other = detailed[(other_size, k)]
        hit_diff = np.asarray(other["per_question_hit"]) - np.asarray(chosen_metrics["per_question_hit"])
        mrr_diff = np.asarray(other["per_question_reciprocal_rank"]) - np.asarray(
            chosen_metrics["per_question_reciprocal_rank"]
        )
        hit_diff_ci = bootstrap_confidence_interval(hit_diff, bootstrap_replicates, seed=1000 + other_size)
        mrr_diff_ci = bootstrap_confidence_interval(mrr_diff, bootstrap_replicates, seed=2000 + other_size)
        if hit_diff_ci[0] <= 0 <= hit_diff_ci[1] and mrr_diff_ci[0] <= 0 <= mrr_diff_ci[1]:
            equivalent_sizes.append(int(other_size))

    rationale = (
        f"Chunk size {chosen_size} ký tự được chọn vì đạt Hit rate@{k} cao nhất "
        f"({selection['hit_rate']:.6f}); trong nhóm này MRR@{k} cao nhất "
        f"({selection['mrr']:.6f}), và đây là kích thước nhỏ nhất đạt cả hai tiêu chí."
    )
    selection_data = {
        **selection,
        "k": k,
        "rationale": rationale,
        "equivalent_sizes": sorted(set(equivalent_sizes)),
        "hit_rate_ci_95": [
            next(row["hit_rate_ci_low"] for row in rows if row["chunk_size"] == chosen_size and row["k"] == k),
            next(row["hit_rate_ci_high"] for row in rows if row["chunk_size"] == chosen_size and row["k"] == k),
        ],
        "mrr_ci_95": [
            next(row["mrr_ci_low"] for row in rows if row["chunk_size"] == chosen_size and row["k"] == k),
            next(row["mrr_ci_high"] for row in rows if row["chunk_size"] == chosen_size and row["k"] == k),
        ],
        "missed_article_ids": next(
            row["missed_article_ids"] for row in rows if row["chunk_size"] == chosen_size and row["k"] == k
        ),
        "question_count": len(questions),
        "bootstrap_replicates": bootstrap_replicates,
        "confidence_note": "Tương đương khi khoảng tin cậy bootstrap ghép cặp 95% của cả Hit rate và MRR chứa 0.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8-sig") as file:
        fieldnames = [
            "chunk_size", "k", "hit_rate", "hit_rate_ci_low", "hit_rate_ci_high", "mrr", "mrr_ci_low",
            "mrr_ci_high", "chunk_count", "average_chars", "max_chars", "index_seconds", "missed_article_ids",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {**row, "missed_article_ids": json.dumps(row["missed_article_ids"], ensure_ascii=False)}
            )
    (output_dir / "selection.json").write_text(
        json.dumps(selection_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _plot_results(rows, output_dir / "figures", chosen_size, k)
    return selection_data


def _parse_sizes(value: str) -> list[int]:
    try:
        sizes = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Kích thước phải là các số nguyên, ngăn cách bằng dấu phẩy.") from error
    if not sizes or any(size < 1 for size in sizes):
        raise argparse.ArgumentTypeError("Cần ít nhất một chunk size nguyên dương.")
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá và chọn kích thước chunk.")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--sizes", type=_parse_sizes, default=DEFAULT_SIZES)
    parser.add_argument("--questions", type=Path, default=config.CHUNK_EVAL_DIR / "questions.csv")
    args = parser.parse_args()
    try:
        selection = run_evaluation(args.questions, args.sizes, args.k)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Lỗi: {error}\n")
    print(selection["rationale"])


if __name__ == "__main__":
    main()
