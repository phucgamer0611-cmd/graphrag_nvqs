import hashlib

import numpy as np
import pytest

from data.src.embeddings import OllamaEmbedder, cosine_similarity_matrix
from data.src.eval_chunk_size import (
    bootstrap_confidence_interval,
    hit_rate_and_mrr,
    per_question_scores,
    select_chunk_size,
    validate_questions,
)


def test_hit_rate_and_mrr_use_first_correct_rank_and_misses():
    result = hit_rate_and_mrr(
        [["1", "2", "1"], ["3", "2"], ["1", "2"]],
        ["1", "2", "3"],
        2,
    )
    assert result["hit_rate"] == pytest.approx(2 / 3)
    assert result["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert result["missed_article_ids"] == ["3"]
    assert per_question_scores([["1"]], ["1"], 1)[:2] == ([1.0], [1.0])


def test_selection_prefers_smallest_size_only_after_both_metrics_tie():
    rows = [
        {"chunk_size": 400, "k": 4, "hit_rate": 0.8, "mrr": 0.5},
        {"chunk_size": 250, "k": 4, "hit_rate": 0.8, "mrr": 0.5},
        {"chunk_size": 200, "k": 4, "hit_rate": 0.7, "mrr": 1.0},
    ]
    selected = select_chunk_size(rows, 4)
    assert selected["chunk_size"] == 250
    assert selected["hit_rate"] == 0.8
    assert selected["mrr"] == 0.5


def test_bootstrap_is_reproducible_and_similarity_is_cosine():
    assert bootstrap_confidence_interval([0, 1, 1], 100, seed=2) == bootstrap_confidence_interval(
        [0, 1, 1], 100, seed=2
    )
    similarities = cosine_similarity_matrix(
        np.array([[1, 0], [0, 1]], dtype=float),
        np.array([[1, 0], [1, 1]], dtype=float),
    )
    np.testing.assert_allclose(similarities, [[1, 1 / np.sqrt(2)], [0, 1 / np.sqrt(2)]])


def test_embedding_cache_works_with_offline_hash_vectors(tmp_path):
    class HashVectorClient:
        def __init__(self):
            self.calls = 0

        def embed(self, model, input):
            self.calls += 1
            vectors = []
            for text in input:
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                vectors.append([value / 255 for value in digest[:8]])
            return type("Response", (), {"embeddings": vectors})()

    client = HashVectorClient()
    first = OllamaEmbedder(model="fake", cache_dir=tmp_path, client=client)
    vectors = first.embed(["question", "document"])
    second = OllamaEmbedder(model="fake", cache_dir=tmp_path, client=client)
    cached = second.embed(["question", "document"])
    assert vectors.shape == (2, 8)
    np.testing.assert_array_equal(vectors, cached)
    assert client.calls == 1


def test_embedding_requests_are_batched_for_limited_memory(tmp_path):
    class HashVectorClient:
        def __init__(self):
            self.batch_lengths = []

        def embed(self, model, input):
            self.batch_lengths.append(len(input))
            vectors = [[float(len(text)), 1.0] for text in input]
            return type("Response", (), {"embeddings": vectors})()

    client = HashVectorClient()
    vectors = OllamaEmbedder(cache_dir=tmp_path, client=client).embed(
        [f"text {index}" for index in range(33)]
    )
    assert vectors.shape == (33, 2)
    assert client.batch_lengths == [32, 1]


def test_validate_questions_requires_schema_and_known_article_ids(tmp_path):
    path = tmp_path / "questions.csv"
    path.write_text("question,article_id\nWhat?,1\n", encoding="utf-8")
    assert validate_questions(path, {"1"})[0]["article_id"] == "1"
    path.write_text("question\nWhat?\n", encoding="utf-8")
    with pytest.raises(ValueError, match="thiếu cột"):
        validate_questions(path, {"1"})
