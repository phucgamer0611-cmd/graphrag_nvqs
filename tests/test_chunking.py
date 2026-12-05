import re

from data.src.chunking import build_chunks
from data.src.build_chunks import build_paper_chunks


def _article():
    points = [
        {"so": "a", "text": "Một nghĩa vụ quan trọng."},
        {"so": "b", "text": "Một nghĩa vụ tiếp theo."},
    ]
    return {
        "dieu": "1",
        "title": "Nội dung chính",
        "chuong": "I Chung",
        "text": "Phần dẫn nhập. 1. Người dân có trách nhiệm. a) Một nghĩa vụ quan trọng. b) Một nghĩa vụ tiếp theo. 2. Điều khoản khác.",
        "khoan": [
            {"so": "1", "text": "Người dân có trách nhiệm.", "diem": points},
            {"so": "2", "text": "Điều khoản khác.", "diem": []},
        ],
    }


def test_build_chunks_preserves_content_and_adds_repeated_headers():
    article = _article()
    chunks = build_chunks([article], max_chars=64)
    assert len(chunks) > 1
    assert all(chunk.n_chars == len(chunk.text) <= 64 for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert not any(re.fullmatch(r"Điều 1\. Nội dung chính", chunk.text) for chunk in chunks)
    assert not chunks[0].text.startswith("Điều 1.")
    assert all(chunk.text.startswith("Điều 1. Nội dung chính\n") for chunk in chunks[1:])
    combined_words = re.findall(r"\w+", " ".join(chunk.text for chunk in chunks), flags=re.UNICODE)
    combined_iter = iter(combined_words)
    for word in re.findall(r"\w+", article["text"], flags=re.UNICODE):
        assert any(candidate == word for candidate in combined_iter)


def test_build_chunks_splits_long_single_point_and_uses_stable_ids():
    article = {
        "dieu": "41",
        "title": "Điều dài",
        "chuong": "V",
        "text": "1. Nghĩa vụ. a) " + "nội dung " * 120,
        "khoan": [
            {
                "so": "1",
                "text": "Nghĩa vụ.",
                "diem": [{"so": "a", "text": "nội dung " * 120}],
            }
        ],
    }
    chunks = build_chunks([article], max_chars=80)
    assert len(chunks) > 2
    assert all(chunk.n_chars <= 80 for chunk in chunks)
    assert chunks[0].chunk_id == "d041-k1-p1"
    assert chunks[-1].chunk_id.endswith(f"p{len(chunks)}")


def test_build_chunks_rejects_nonpositive_limit_and_skips_empty_article():
    import pytest

    with pytest.raises(ValueError, match="max_chars"):
        build_chunks([], 0)
    assert build_chunks([{"dieu": "1", "title": "", "text": "", "khoan": []}], 20) == []


def test_paper_chunks_use_estimated_token_window_with_overlap():
    article = {
        "dieu": "1",
        "title": "Tên",
        "chuong": "I",
        "text": "một hai ba bốn năm sáu bảy tám chín mười",
        "khoan": [],
    }
    chunks = build_paper_chunks([article], tokens=10, overlap=2)
    assert len(chunks) > 1
    assert chunks[0].chunk_id == "d001-paper-p1"
    assert chunks[1].text.startswith("Điều 1. Tên\n")
    assert all(chunk.n_tokens_est <= 10 for chunk in chunks)
    assert set(chunks[0].text.split()) & set(chunks[1].text.split())
