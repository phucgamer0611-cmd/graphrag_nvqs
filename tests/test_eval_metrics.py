import csv
import json

import numpy as np
import pytest

from data.src.chunking import Chunk
from data.src.eval_chunk_size import (
    _per_question_scores,
    bootstrap_confidence_interval,
    select_chunk_size,
    validate_questions,
)


def _chunk(doc_id, start, end):
    return Chunk(
        chunk_id=f"{doc_id}_{start}",
        doc_id=doc_id,
        index=start + 1,
        text="x" * (end - start),
        char_start=start,
        char_end=end,
        n_tokens=10,
    )


def test_hit_and_mrr_require_same_document_and_character_overlap():
    chunks = [_chunk("ep_001", 0, 20), _chunk("ep_002", 0, 20), _chunk("ep_001", 20, 40)]
    questions = [
        {"doc_id": "ep_001", "char_start": 19, "char_end": 24},
        {"doc_id": "ep_002", "char_start": 10, "char_end": 12},
    ]
    scores = _per_question_scores(
        np.array([[0.9, 0.8, 0.7], [0.8, 0.9, 0.1]]),
        chunks,
        questions,
        k=2,
    )

    assert scores["per_question_hit"] == [1.0, 1.0]
    assert scores["per_question_reciprocal_rank"] == [1.0, 1.0]
    partial = _per_question_scores(
        np.array([[0.9, 0.8, 0.7]]),
        chunks,
        [questions[0]],
        k=1,
    )
    assert partial["hit_rate"] == 1


def test_select_chunk_size_uses_smallest_joint_best_and_ci_fallback():
    joint = select_chunk_size(
        [
            {"chunk_size": 200, "k": 4, "hit_rate": 1, "mrr": 0.8},
            {"chunk_size": 100, "k": 4, "hit_rate": 1, "mrr": 0.8},
            {"chunk_size": 50, "k": 4, "hit_rate": 0.9, "mrr": 0.8},
        ],
        4,
    )
    assert joint["chunk_size"] == 100
    assert joint["fallback_used"] is False

    fallback = select_chunk_size(
        [
            {
                "chunk_size": 100,
                "k": 4,
                "hit_rate": 1,
                "mrr": 0.6,
                "mrr_ci_low": 0.5,
                "mrr_ci_high": 0.7,
            },
            {
                "chunk_size": 200,
                "k": 4,
                "hit_rate": 0.9,
                "mrr": 0.8,
                "mrr_ci_low": 0.55,
                "mrr_ci_high": 0.85,
            },
        ],
        4,
    )
    assert fallback["chunk_size"] == 100
    assert fallback["fallback_used"] is True


def test_bootstrap_is_reproducible_and_questions_require_valid_spans(tmp_path):
    assert bootstrap_confidence_interval([0, 1, 1], 100, seed=2) == bootstrap_confidence_interval(
        [0, 1, 1], 100, seed=2
    )
    documents = [{"doc_id": "ep_001", "text": "abcdefghij"}]
    path = tmp_path / "questions.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["question", "doc_id", "char_start", "char_end", "reviewed"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "question": "How does the guest describe the central theme?",
                "doc_id": "ep_001",
                "char_start": 2,
                "char_end": 5,
                "reviewed": "false",
            }
        )
    assert validate_questions(path, documents)[0]["reviewed"] is False
    path.write_text(
        "question,doc_id,char_start,char_end,reviewed\nQuestion?,ep_001,0,20,false\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside"):
        validate_questions(path, documents)


def test_selection_rejects_missing_k_results():
    with pytest.raises(ValueError, match="No evaluation results"):
        select_chunk_size([], 4)
