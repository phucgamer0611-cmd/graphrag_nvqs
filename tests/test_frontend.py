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
    article = {
        "dieu": "1",
        "title": "Phạm vi",
        "chuong": "I Chung",
        "text": "Nội dung Điều một.",
        "khoan": [],
    }
    (processed / "articles.jsonl").write_text(json.dumps(article, ensure_ascii=False) + "\n", encoding="utf-8")
    (processed / "chunks.jsonl").write_text(
        json.dumps(
            {
                "chunk_id": "d001-p1",
                "dieu": "1",
                "title": "Phạm vi",
                "text": "Nội dung Điều một.",
                "n_chars": 19,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (eda / "eda_stats.json").write_text(
        json.dumps(
            {
                "total_chars": 19,
                "estimated_tokens": 8,
                "chars_per_token": 2.3,
                "chapter_count": 1,
                "article_count": 1,
                "clause_count": 0,
                "point_count": 0,
                "articles_over_1500_chars": 0,
                "clauses_per_article": {"article_ratio_with_clauses": 0},
                "clause_length_chars": {"ratio_with_points": 0},
            }
        ),
        encoding="utf-8",
    )
    (eda / "eda_report.md").write_text("# Báo cáo mẫu\n\nNội dung.", encoding="utf-8")
    (eda / "figures").mkdir()
    for name in ("article_lengths.png", "clauses_per_article.png", "keyword_frequency.png"):
        (eda / "figures" / name).write_bytes(b"png")
    (chunk_eval / "selection.json").write_text(
        json.dumps(
            {
                "chunk_size": 800,
                "k": 4,
                "hit_rate": 1.0,
                "mrr": 1.0,
                "rationale": "Kết quả mẫu.",
                "equivalent_sizes": [800],
                "missed_article_ids": [],
            }
        ),
        encoding="utf-8",
    )
    with (chunk_eval / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "chunk_size", "k", "hit_rate", "hit_rate_ci_low", "hit_rate_ci_high", "mrr",
                "mrr_ci_low", "mrr_ci_high", "chunk_count", "average_chars", "max_chars", "index_seconds",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "chunk_size": 800,
                "k": 4,
                "hit_rate": 1,
                "hit_rate_ci_low": 1,
                "hit_rate_ci_high": 1,
                "mrr": 1,
                "mrr_ci_low": 1,
                "mrr_ci_high": 1,
                "chunk_count": 1,
                "average_chars": 19,
                "max_chars": 19,
                "index_seconds": 0.1,
            }
        )
    app = create_app(
        {
            "TESTING": True,
            "USE_FAKE_SERVICE": True,
            "PROCESSED_DIR": processed,
            "EDA_DIR": eda,
            "CHUNK_EVAL_DIR": chunk_eval,
        }
    )
    return app.test_client()


def test_all_pages_render_with_data_and_fake_answers(client):
    for path in ("/", "/data", "/chunk-size", "/ask", "/healthz"):
        assert client.get(path).status_code == 200
    assert b"Chunk size" in client.get("/chunk-size").data
    response = client.post("/ask", data={"question": "Ai có nghĩa vụ?"})
    assert response.status_code == 200
    assert b"normal" in response.data
    assert b"Ng\xe1\xbb\xaf c\xe1\xba\xa3nh \xc4\x91\xc3\xa3 d\xc3\xb9ng" in response.data
    assert client.get("/healthz").json["status"] == "ok"


def test_missing_result_files_show_friendly_messages(tmp_path):
    app = create_app(
        {
            "TESTING": True,
            "USE_FAKE_SERVICE": True,
            "PROCESSED_DIR": tmp_path / "processed",
            "EDA_DIR": tmp_path / "eda",
            "CHUNK_EVAL_DIR": tmp_path / "chunk_eval",
        }
    )
    client = app.test_client()
    for path in ("/", "/data", "/chunk-size", "/ask", "/healthz"):
        response = client.get(path)
        assert response.status_code == 200
    assert b"Ch\xc6\xb0a c\xc3\xb3 th\xe1\xbb\x91ng k\xc3\xaa EDA" in client.get("/data").data
    assert b"Ch\xc6\xb0a c\xc3\xb3 k\xe1\xba\xbft qu\xe1\xba\xa3 \xc4\x91\xc3\xa1nh gi\xc3\xa1" in client.get(
        "/chunk-size"
    ).data


def test_unimplemented_real_service_shows_friendly_ask_notice(tmp_path):
    app = create_app(
        {
            "TESTING": True,
            "USE_FAKE_SERVICE": False,
            "PROCESSED_DIR": tmp_path / "processed",
            "EDA_DIR": tmp_path / "eda",
            "CHUNK_EVAL_DIR": tmp_path / "chunk_eval",
        }
    )
    response = app.test_client().post("/ask", data={"question": "Hỏi thử"})
    assert response.status_code == 200
    assert "Dịch vụ hỏi đáp thật chưa được cài đặt".encode() in response.data
