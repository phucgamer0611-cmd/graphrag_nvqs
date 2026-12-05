import json

from evaluate.build_pending import build_pending


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_pending_blinds_conditions_and_adds_twenty_percent_swaps(tmp_path):
    questions_path = tmp_path / "questions.jsonl"
    answers_dir = tmp_path / "answers"
    pending_path = tmp_path / "work" / "pending.jsonl"
    key_path = tmp_path / "work" / "key.json"
    questions = [
        {"question_id": f"q{index:03d}", "question": f"How do broad themes connect across examples {index}?"}
        for index in range(1, 31)
    ]
    _write_jsonl(questions_path, questions)
    for condition in ("ss", "c0", "c1"):
        _write_jsonl(
            answers_dir / f"{condition}.jsonl",
            [
                {
                    "question_id": question["question_id"],
                    "answer": "The response describes recurring themes.",
                    "context": [{"text": f"Hidden context for {condition}"}],
                }
                for question in questions
            ],
        )

    stats = build_pending(
        questions_path,
        answers_dir,
        pending_path,
        key_path,
        seed=42,
    )
    pending_text = pending_path.read_text(encoding="utf-8")
    pending = [json.loads(line) for line in pending_text.splitlines()]
    key = json.loads(key_path.read_text(encoding="utf-8"))

    assert stats == {
        "question_count": 30,
        "condition_count": 3,
        "comparison_count": 90,
        "swapped_count": 18,
        "pending_count": 108,
    }
    assert len(pending) == 108
    assert not any(token in pending_text for token in ('"c0"', '"c1"', '"ss"'))
    assert not any("context" in row for row in pending)
    assert sum(entry["is_swapped"] for entry in key.values()) == 18
    for entry in key.values():
        assert entry["condition_a"] in {"c0", "c1", "ss"}
        assert entry["condition_b"] in {"c0", "c1", "ss"}
    assert all(not question["question_id"] in pending_text for question in questions)
