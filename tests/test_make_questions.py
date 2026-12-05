import json

from data.src.make_questions import _filter_similar, _is_valid_question, make_questions


class FakeClient:
    def generate(self, **kwargs):
        return type(
            "Response",
            (),
            {
                "response": "How does research culture influence product design and broader creative collaboration?"
            },
        )()


class FakeEmbedder:
    calls = 0

    def embed(self, texts):
        self.calls += 1
        return [[1.0, 0.0] for _ in texts]


def test_question_filter_rejects_vague_and_duplicate_questions():
    assert _is_valid_question(
        "How does Alice Steinglass explain the role of product design?"
    )
    assert not _is_valid_question("What is discussed in this episode?")
    candidates = [{"question": "Question A"}, {"question": "Question B"}]
    assert _filter_similar(candidates, FakeEmbedder(), threshold=0.92) == [candidates[0]]


def test_make_questions_writes_auto_filtered_unreviewed_csv(tmp_path):
    text = " ".join(f"transcriptword{index}" for index in range(250))
    docs_path = tmp_path / "documents.jsonl"
    docs_path.write_text(
        json.dumps({"doc_id": "ep_001", "title": "Sample episode", "text": text}) + "\n",
        encoding="utf-8",
    )

    rows = make_questions(
        target_questions=1,
        documents_path=docs_path,
        suggested_path=tmp_path / "questions_suggested.csv",
        questions_path=tmp_path / "questions.csv",
        cache_dir=tmp_path / "cache",
        client=FakeClient(),
        embedder=FakeEmbedder(),
    )

    assert len(rows) == 1
    assert rows[0]["reviewed"] == "false"
    assert (tmp_path / "questions.csv").read_text(encoding="utf-8-sig").splitlines()[0] == (
        "question_id,question,doc_id,char_start,char_end,reviewed"
    )
