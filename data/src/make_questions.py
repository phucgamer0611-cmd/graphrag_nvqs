"""Generate and automatically filter source-span questions for chunk evaluation."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any

import ollama
import numpy as np

import config
from data.src.build_chunks import read_jsonl
from data.src.embeddings import OllamaEmbedder, cosine_similarity_matrix

TARGET_QUESTIONS = 60
WORDS_PER_SEGMENT = 150
FORBIDDEN = re.compile(
    r"\b(this passage|the passage|the text|this text|this episode|the episode|"
    r"the speaker|the guest|the transcript|this transcript)\b",
    re.IGNORECASE,
)


def _sample_segments(
    documents: list[dict[str, Any]],
    candidate_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    segments = []
    allocations = [candidate_count // len(documents)] * len(documents)
    for index in range(candidate_count % len(documents)):
        allocations[index] += 1
    for document, count in zip(documents, allocations):
        text = document["text"]
        words = list(re.finditer(r"\S+", text))
        if len(words) < WORDS_PER_SEGMENT:
            continue
        max_start = len(words) - WORDS_PER_SEGMENT
        starts = set()
        for index in range(count):
            even_start = round((index + 0.5) * (max_start + 1) / max(count, 1))
            jitter = rng.randint(-min(30, max_start), min(30, max_start)) if max_start else 0
            starts.add(min(max(even_start + jitter, 0), max_start))
        for word_start in sorted(starts):
            word_end = word_start + WORDS_PER_SEGMENT
            char_start = words[word_start].start()
            char_end = words[word_end - 1].end()
            segments.append(
                {
                    "doc_id": document["doc_id"],
                    "title": document["title"],
                    "char_start": char_start,
                    "char_end": char_end,
                    "source_text": text[char_start:char_end],
                }
            )
    return segments


def _question_cache_path(segment: dict[str, Any], cache_dir: Path) -> Path:
    key = hashlib.sha256(
        (config.GENERATION_MODEL + "\0" + segment["source_text"]).encode("utf-8")
    ).hexdigest()
    return cache_dir / f"{key}.json"


def _generate_question(
    segment: dict[str, Any],
    client: Any,
    cache_dir: Path,
) -> tuple[str, bool]:
    cache_path = _question_cache_path(segment, cache_dir)
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return str(cached["question"]), False
    prompt = (
        "Write exactly one self-contained English question that can be answered from the "
        "excerpt below. Name the people, organization, topic, or event needed to understand "
        "the question without the excerpt. Ask about an idea or explanation, not a single "
        "isolated fact. Do not refer to an episode, transcript, passage, speaker, or guest. "
        "Return only the question.\n\n"
        f"Episode: {segment['title']}\nExcerpt:\n{segment['source_text']}"
    )
    response = client.generate(
        model=config.GENERATION_MODEL,
        prompt=prompt,
        options={"temperature": 0.2, "num_predict": 128},
    )
    question = str(response.response).strip().strip('"“”')
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"question": question}, ensure_ascii=False), encoding="utf-8")
    return question, True


def _is_valid_question(question: str) -> bool:
    return len(question.split()) >= 8 and not FORBIDDEN.search(question) and "?" in question


def _filter_similar(
    candidates: list[dict[str, Any]],
    embedder: Any,
    threshold: float,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    vectors = np.asarray(embedder.embed([item["question"] for item in candidates]), dtype=float)
    similarity = cosine_similarity_matrix(vectors, vectors)
    accepted = []
    accepted_indices: set[int] = set()
    for index, candidate in enumerate(candidates):
        if all(
            float(similarity[index, kept_index]) <= threshold
            for kept_index in accepted_indices
        ):
            accepted.append(candidate)
            accepted_indices.add(index)
    return accepted


def make_questions(
    *,
    target_questions: int = TARGET_QUESTIONS,
    documents_path: Path = config.PROCESSED_DIR / "documents.jsonl",
    suggested_path: Path = config.CHUNK_EVAL_DIR / "questions_suggested.csv",
    questions_path: Path = config.CHUNK_EVAL_DIR / "questions.csv",
    cache_dir: Path = config.PROCESSED_DIR / "question_cache",
    client: Any | None = None,
    embedder: Any | None = None,
) -> list[dict[str, Any]]:
    if target_questions < 1:
        raise ValueError("target_questions must be positive.")
    documents = read_jsonl(documents_path)
    if not documents:
        raise ValueError("No documents are available for question generation.")
    model_client = client or ollama.Client(host=config.OLLAMA_HOST)
    vector_model = embedder or OllamaEmbedder()
    accepted: list[dict[str, Any]] = []
    calls = 0
    for candidate_count in sorted(set((target_questions, math.ceil(target_questions * 1.25), target_questions * 2))):
        segments = _sample_segments(documents, candidate_count, config.DATA_SEED)
        candidates = []
        for index, segment in enumerate(segments, start=1):
            question, generated = _generate_question(segment, model_client, cache_dir)
            calls += int(generated)
            if _is_valid_question(question):
                candidates.append({**segment, "question": question})
            if index % 10 == 0:
                print(
                    f"Question candidates {index}/{len(segments)}; "
                    f"LLM calls this run {calls}; accepted before deduplication {len(candidates)}."
                )
        unique_text = set()
        unique_candidates = []
        for candidate in candidates:
            normalized = re.sub(r"\W+", " ", candidate["question"].lower()).strip()
            if normalized not in unique_text:
                unique_text.add(normalized)
                unique_candidates.append(candidate)
        accepted = _filter_similar(unique_candidates, vector_model, 0.92)
        print(
            f"Automatic filter kept {len(accepted)}/{len(segments)} questions "
            f"at cosine threshold 0.92; human-reviewed=false."
        )
        if len(accepted) >= target_questions:
            accepted = accepted[:target_questions]
            break
    if len(accepted) < target_questions:
        raise RuntimeError(
            f"Only {len(accepted)} questions passed the automatic filters; "
            f"{target_questions} are required. Cached generations can be resumed."
        )

    fields = ["question_id", "question", "doc_id", "char_start", "char_end", "reviewed"]
    for index, row in enumerate(accepted, start=1):
        row["question_id"] = f"q{index:03d}"
        row["reviewed"] = "false"
    suggested_path.parent.mkdir(parents=True, exist_ok=True)
    for path in (suggested_path, questions_path):
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows({field: row[field] for field in fields} for row in accepted)
    print(f"LLM calls this run: {calls}. Questions remain unreviewed by a human.")
    return accepted


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate source-span chunk evaluation questions.")
    parser.add_argument("--target", type=int, default=TARGET_QUESTIONS)
    args = parser.parse_args()
    make_questions(target_questions=args.target)


if __name__ == "__main__":
    main()
