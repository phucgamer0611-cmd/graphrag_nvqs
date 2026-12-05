"""Build blinded pairwise judgments and a separate local answer key."""

import argparse
import itertools
import json
import random
from pathlib import Path
from typing import Any

import config

ROOT = Path(config.ROOT_DIR)
QUESTIONS_PATH = ROOT / "evaluate" / "questions" / "sensemaking_30.jsonl"
ANSWERS_DIR = ROOT / "evaluate" / "answers"
PENDING_PATH = ROOT / "evaluate" / "work" / "pending.jsonl"
KEY_PATH = ROOT / "evaluate" / "work" / "key.json"
SEED = 42


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation input: {path}")
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _available_answer_conditions(answers_dir: Path) -> list[str]:
    manifest_path = answers_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        conditions = manifest.get("conditions")
        if not isinstance(conditions, list):
            raise ValueError("Answer manifest does not contain a conditions list.")
        return [
            condition
            for condition in ("ss", "c0", "c1", "c2", "c3")
            if condition in conditions
            and (answers_dir / f"{condition}.jsonl").is_file()
        ]
    return [
        condition
        for condition in ("ss", "c0", "c1", "c2", "c3")
        if (answers_dir / f"{condition}.jsonl").is_file()
    ]


def build_pending(
    questions_path: Path = QUESTIONS_PATH,
    answers_dir: Path = ANSWERS_DIR,
    pending_path: Path = PENDING_PATH,
    key_path: Path = KEY_PATH,
    *,
    seed: int = SEED,
) -> dict[str, int]:
    questions = _read_jsonl(questions_path)
    if len(questions) != 30:
        raise ValueError(f"Expected 30 questions, found {len(questions)}.")
    question_by_id = {str(row["question_id"]): row for row in questions}
    if len(question_by_id) != len(questions):
        raise ValueError("Question IDs must be unique.")

    conditions = _available_answer_conditions(answers_dir)
    graph_conditions = [condition for condition in conditions if condition.startswith("c")]
    if "ss" not in conditions or not graph_conditions:
        raise ValueError("Pairwise evaluation requires SS and at least one graph condition.")

    answers: dict[str, dict[str, dict[str, Any]]] = {}
    for condition in conditions:
        rows = _read_jsonl(answers_dir / f"{condition}.jsonl")
        answers[condition] = {str(row["question_id"]): row for row in rows}
        missing = set(question_by_id) - set(answers[condition])
        extra = set(answers[condition]) - set(question_by_id)
        failed = [
            question_id
            for question_id, row in answers[condition].items()
            if row.get("error") or not str(row.get("answer") or "").strip()
        ]
        if missing or extra or failed or len(rows) != len(answers[condition]):
            raise ValueError(
                f"Condition {condition} is incomplete: "
                f"{len(missing)} missing, {len(extra)} extra, "
                f"{len(failed)} failed or empty answers."
            )

    comparison_conditions = [
        (condition, "ss") for condition in graph_conditions
    ] + list(itertools.combinations(graph_conditions, 2))
    comparisons = []
    for question_id, question in question_by_id.items():
        for condition_first, condition_second in comparison_conditions:
            comparisons.append(
                {
                    "question_id": question_id,
                    "question": str(question["question"]),
                    "condition_first": condition_first,
                    "condition_second": condition_second,
                    "first_answer": answers[condition_first][question_id],
                    "second_answer": answers[condition_second][question_id],
                }
            )
    rng = random.Random(seed)
    rng.shuffle(comparisons)
    swap_count = round(len(comparisons) * 0.2)
    swap_indexes = set(rng.sample(range(len(comparisons)), swap_count))

    prepared_rows = []
    prepared_keys = []
    for index, comparison in enumerate(comparisons):
        comparison_id = f"comparison_{index + 1:04d}"
        first_answer = comparison["first_answer"]
        second_answer = comparison["second_answer"]
        if rng.random() < 0.5:
            label_a, label_b = first_answer, second_answer
            condition_a = comparison["condition_first"]
            condition_b = comparison["condition_second"]
        else:
            label_a, label_b = second_answer, first_answer
            condition_a = comparison["condition_second"]
            condition_b = comparison["condition_first"]
        prepared_rows.append(
            {
                "question": comparison["question"],
                "answer_a": str(label_a.get("answer") or ""),
                "answer_b": str(label_b.get("answer") or ""),
            }
        )
        prepared_keys.append(
            {
                "comparison_id": comparison_id,
                "question_id": comparison["question_id"],
                "is_swapped": False,
                "condition_a": condition_a,
                "condition_b": condition_b,
                "context_a": label_a.get("context", []),
                "context_b": label_b.get("context", []),
            }
        )

        if index in swap_indexes:
            prepared_rows.append(
                {
                    "question": comparison["question"],
                    "answer_a": str(label_b.get("answer") or ""),
                    "answer_b": str(label_a.get("answer") or ""),
                }
            )
            prepared_keys.append(
                {
                    "comparison_id": comparison_id,
                    "question_id": comparison["question_id"],
                    "is_swapped": True,
                    "condition_a": condition_b,
                    "condition_b": condition_a,
                    "context_a": label_b.get("context", []),
                    "context_b": label_a.get("context", []),
                }
            )

    order = list(range(len(prepared_rows)))
    rng.shuffle(order)
    pending_rows = []
    key: dict[str, Any] = {}
    for index, prepared_index in enumerate(order, start=1):
        pair_id = f"pair_{index:04d}"
        pending_rows.append(
            {"pair_id": pair_id, **prepared_rows[prepared_index]}
        )
        key[pair_id] = prepared_keys[prepared_index]

    pending_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    pending_temporary = pending_path.with_suffix(pending_path.suffix + ".tmp")
    key_temporary = key_path.with_suffix(key_path.suffix + ".tmp")
    pending_temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pending_rows),
        encoding="utf-8",
    )
    key_temporary.write_text(
        json.dumps(key, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pending_temporary.replace(pending_path)
    key_temporary.replace(key_path)
    return {
        "question_count": len(questions),
        "condition_count": len(conditions),
        "comparison_count": len(comparisons),
        "swapped_count": swap_count,
        "pending_count": len(pending_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--answers-dir", type=Path, default=ANSWERS_DIR)
    parser.add_argument("--pending", type=Path, default=PENDING_PATH)
    parser.add_argument("--key", type=Path, default=KEY_PATH)
    args = parser.parse_args()
    print(
        json.dumps(
            build_pending(
                args.questions,
                args.answers_dir,
                args.pending,
                args.key,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
