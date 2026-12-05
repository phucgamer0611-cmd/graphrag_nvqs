from data.src.preprocess import clean_text, parse_articles


def test_clean_text_removes_page_numbers_footnotes_and_markers():
    cleaned, log = clean_text(
        [
            "1\nĐiều 1. Nội dung1.\n1 Điều này được sửa đổi theo Luật số 2.\nDòng chú thích tiếp",
            "2\nĐiều 2. Văn bản.",
        ]
    )
    assert "Điều 1. Nội dung." in cleaned
    assert "Điều 2. Văn bản." in cleaned
    assert "Dòng chú thích" not in cleaned
    assert log["footnote_lines_removed"] == 2
    assert log["footnote_marker_positions_removed"] == 1


def test_parse_articles_extracts_chapter_clauses_and_points():
    articles, warnings = parse_articles(
        "Chương I\nQuy định chung\nĐiều 1. Phạm vi\n"
        "Mở đầu.\n1. Khoản thứ nhất.\na) Điểm thứ nhất.\n"
        "Điều 2. Đối tượng\nNội dung."
    )
    assert warnings == []
    assert articles[0]["chuong"] == "I Quy định chung"
    assert articles[0]["khoan"][0]["so"] == "1"
    assert articles[0]["khoan"][0]["diem"][0]["so"] == "a"
    assert articles[1]["khoan"] == []


def test_parse_articles_reports_number_gaps_and_empty_articles():
    _, warnings = parse_articles("Điều 1. Một\nĐiều 3. Ba\n")
    assert "Nhảy số Điều từ 1 đến 3" in warnings
