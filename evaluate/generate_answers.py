"""Generate cached answers for each available experimental condition."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import config
from backend.service import get_service

ROOT = Path(config.ROOT_DIR)
QUESTIONS_PATH = ROOT / "evaluate" / "questions" / "sensemaking_30.jsonl"
ANSWERS_DIR = ROOT / "evaluate" / "answers"
ANSWER_VERSION = "podcast-answer-v1"
EVALUATED_CONDITIONS = ("ss", "c0", "c1", "c2", "c3")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation input: {path}")
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _graph_fingerprint() -> str:
    path = ROOT / "evaluate" / "results" / "graph_stats.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing graph statistics: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cache_key(question: str, condition: str, graph_fingerprint: str) -> str:
    value = "\0".join(
        (
            ANSWER_VERSION,
            question,
            condition,
            config.GENERATION_MODEL,
            config.EMBEDDING_MODEL,
            str(config.CTX_TOKENS),
            graph_fingerprint,
        )
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _load_existing(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    return {
        row["question_id"]: row
        for row in _read_jsonl(path)
        if isinstance(row, dict) and row.get("question_id")
    }


def _write_jsonl(path: Path, rows: dict[str, dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in rows.values()
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def generate_answers(
    service: Any,
    questions: list[dict[str, Any]],
    output_dir: Path = ANSWERS_DIR,
) -> dict[str, int]:
    if len(questions) != 30:
        raise ValueError(f"Expected exactly 30 questions, found {len(questions)}.")
    available = service.available_conditions()
    conditions = [
        condition for condition in EVALUATED_CONDITIONS if condition in available
    ]
    if not conditions:
        raise RuntimeError(
            "No experiment conditions are available. Build and verify the graph index first."
        )
    graph_fingerprint = _graph_fingerprint()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Generating at most {len(questions) * len(conditions)} answers "
        f"for {len(questions)} questions and conditions {conditions}."
    )
    completed: dict[str, int] = {}
    manifest = {
        "answer_version": ANSWER_VERSION,
        "conditions": conditions,
        "question_count": len(questions),
        "graph_fingerprint": graph_fingerprint,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_temporary = manifest_path.with_suffix(".json.tmp")
    manifest_temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest_temporary.replace(manifest_path)
    for condition in conditions:
        path = output_dir / f"{condition}.jsonl"
        records = _load_existing(path)
        for position, question in enumerate(questions, start=1):
            question_id = str(question["question_id"])
            cache_key = _cache_key(
                str(question["question"]),
                condition,
                graph_fingerprint,
            )
            cached = records.get(question_id)
            if cached and cached.get("cache_key") == cache_key and not cached.get("error"):
                continue
            answer = service.answer(condition, str(question["question"]))
            record = {
                "question_id": question_id,
                "condition": condition,
                "question": question["question"],
                "answer": answer.text,
                "ctx_tokens": answer.ctx_tokens,
                "llm_calls": answer.llm_calls,
                "seconds": answer.seconds,
                "context": [
                    {
                        "kind": item.kind,
                        "ref_id": item.ref_id,
                        "title": item.title,
                        "text": item.text,
                        "score": item.score,
                    }
                    for item in answer.context
                ],
                "error": answer.error,
                "cache_key": cache_key,
            }
            records[question_id] = record
            _write_jsonl(path, records)
            print(
                f"{condition}: {position}/{len(questions)} "
                f"({answer.llm_calls} model calls, {answer.seconds:.1f}s)"
            )
        completed[condition] = sum(
            1 for row in records.values() if row.get("cache_key") and not row.get("error")
        )
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--output-dir", type=Path, default=ANSWERS_DIR)
    args = parser.parse_args()
    questions = _read_jsonl(args.questions)
    if len(questions) != 30:
        raise ValueError(f"Expected exactly 30 sensemaking questions, found {len(questions)}.")
    results = generate_answers(get_service(), questions, args.output_dir)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
