from data.src.eda import calculate_stats, render_report


def test_calculate_stats_uses_articles_and_stopwords():
    articles = [
        {
            "dieu": "1",
            "title": "Độ tuổi",
            "chuong": "I Chung",
            "text": "Công dân thực hiện nghĩa vụ",
            "khoan": [{"so": "1", "text": "Công dân thực hiện nghĩa vụ", "diem": [{"so": "a", "text": "Tuổi"}]}],
        },
        {"dieu": "2", "title": "Đăng ký", "chuong": "I Chung", "text": "Đăng ký nghĩa vụ", "khoan": []},
    ]
    stats = calculate_stats(articles, chars_per_token=2, stopwords={"nghĩa", "vụ"})
    assert stats["total_chars"] == 43
    assert stats["estimated_tokens"] == 22
    assert stats["article_count"] == 2
    assert stats["clause_count"] == 1
    assert stats["point_count"] == 1
    assert stats["clauses_per_article"]["article_ratio_with_clauses"] == 0.5
    assert all(item["term"] not in {"nghĩa", "vụ"} for item in stats["keywords"])


def test_eda_rejects_empty_data_and_report_contains_measured_stats():
    import pytest

    with pytest.raises(ValueError, match="Không có Điều"):
        calculate_stats([])
    stats = calculate_stats(
        [{"dieu": "1", "title": "A", "chuong": "I", "text": "abc", "khoan": []}],
        stopwords=set(),
    )
    assert "| Số Điều | 1 |" in render_report(stats)
