import csv
import json

import pytest

from frontend.app import create_app


@pytest.fixture
def client(tmp_path):
    processed = tmp_path / "processed"
    eda = tmp_path / "eda"
    chunk_eval = tmp_path / "chunk_eval"
    for path in (processed, eda, chunk_eval):
        path.mkdir()
    document = {
        "doc_id": "ep_001",
        "title": "Sample podcast",
        "text": "Host: A transcript about research and product design.",
    }
    (processed / "documents.jsonl").write_text(
        json.dumps(document) + "\n", encoding="utf-8"
    )
    (processed / "chunks.jsonl").write_text(
        json.dumps(
            {
                "chunk_id": "ep_001_0001",
                "doc_id": "ep_001",
                "index": 1,
                "text": document["text"],
                "char_start": 0,
                "char_end": len(document["text"]),
                "n_tokens": 10,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (eda / "eda_stats.json").write_text(
        json.dumps(
            {
                "document_count": 1,
                "total_chars": len(document["text"]),
                "total_words": 9,
                "total_tokens": 10,
                "speaker_turns": 1,
                "episodes": [],
            }
        ),
        encoding="utf-8",
    )
    (eda / "eda_report.md").write_text("# Báo cáo mẫu\n\nNội dung.", encoding="utf-8")
    (eda / "figures").mkdir()
    for name in ("episode_lengths.png", "episode_tokens.png", "speaker_turns.png"):
        (eda / "figures" / name).write_bytes(b"png")
    (chunk_eval / "selection.json").write_text(
        json.dumps(
            {
                "chunk_size": 200,
                "chunk_size_unit": "tokens",
                "k": 4,
                "hit_rate": 1.0,
                "mrr": 1.0,
                "hit_rate_ci_95": [1.0, 1.0],
                "mrr_ci_95": [1.0, 1.0],
                "rationale": "Kết quả mẫu.",
                "equivalent_sizes": [200],
                "question_count": 60,
                "reviewed_count": 0,
            }
        ),
        encoding="utf-8",
    )
    with (chunk_eval / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "chunk_size", "k", "hit_rate", "hit_rate_ci_low", "hit_rate_ci_high",
                "mrr", "mrr_ci_low", "mrr_ci_high", "chunk_count", "average_chars",
                "max_chars", "index_seconds",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "chunk_size": 200,
                "k": 4,
                "hit_rate": 1,
                "hit_rate_ci_low": 1,
                "hit_rate_ci_high": 1,
                "mrr": 1,
                "mrr_ci_low": 1,
                "mrr_ci_high": 1,
                "chunk_count": 1,
                "average_chars": len(document["text"]),
                "max_chars": len(document["text"]),
                "index_seconds": 0.1,
            }
        )
    (chunk_eval / "figures").mkdir()
    for name in ("hit_rate.png", "mrr.png"):
        (chunk_eval / "figures" / name).write_bytes(b"png")
    app = create_app(
        {
            "TESTING": True,
            "USE_FAKE_SERVICE": True,
            "PROCESSED_DIR": processed,
            "EDA_DIR": eda,
            "CHUNK_EVAL_DIR": chunk_eval,
            "GRAPH_STATS_PATH": tmp_path / "graph_stats.json",
            "EVALUATION_DIR": tmp_path / "evaluation",
            "PAPER_REFERENCE_PATH": tmp_path / "paper_reference.json",
            "ASK_TIMEOUT_SECONDS": 1,
        }
    )
    return app.test_client()


def test_all_pages_render_with_podcast_data_and_fake_answers(client):
    for path in (
        "/",
        "/data",
        "/chunk-size",
        "/ask",
        "/graph",
        "/evaluation",
        "/healthz",
    ):
        assert client.get(path).status_code == 200
    assert b"200 token" in client.get("/chunk-size").data
    assert b"ep_001" in client.get("/data?doc_id=ep_001").data
    response = client.post(
        "/ask",
        data={"question": "How does research shape product design?"},
    )
    assert response.status_code == 200
    assert b"normal" in response.data
    assert b"Ng\xe1\xbb\xaf c\xe1\xba\xa3nh" in response.data
    assert client.get("/healthz").json["status"] == "ok"


def test_missing_result_files_show_friendly_messages(tmp_path):
    app = create_app(
        {
            "TESTING": True,
            "USE_FAKE_SERVICE": True,
            "PROCESSED_DIR": tmp_path / "processed",
            "EDA_DIR": tmp_path / "eda",
            "CHUNK_EVAL_DIR": tmp_path / "chunk_eval",
            "GRAPH_STATS_PATH": tmp_path / "graph_stats.json",
            "EVALUATION_DIR": tmp_path / "evaluation",
            "PAPER_REFERENCE_PATH": tmp_path / "paper_reference.json",
            "ASK_TIMEOUT_SECONDS": 1,
        }
    )
    client = app.test_client()
    for path in (
        "/",
        "/data",
        "/chunk-size",
        "/ask",
        "/graph",
        "/evaluation",
        "/healthz",
    ):
        assert client.get(path).status_code == 200
    assert b"Ch\xc6\xb0a c\xc3\xb3 th\xe1\xbb\x91ng k\xc3\xaa EDA" in client.get("/data").data
    assert b"Ch\xc6\xb0a c\xc3\xb3 k\xe1\xba\xbft qu\xe1\xba\xa3" in client.get("/chunk-size").data


def test_service_contract_order_is_condition_then_question():
    from backend.fake_service import FakeService
    from backend.service import CONDITIONS

    answer = FakeService().answer("normal", "What did the guest discuss?")
    assert answer.condition == "normal"
    assert answer.question == "What did the guest discuss?"
    assert CONDITIONS == ("normal", "ss", "c0", "c1", "c2", "c3", "ts")
