"""Trích xuất và chuẩn hóa văn bản luật từ PDF."""

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pymupdf

import config

ARTICLE_RE = re.compile(r"^\s*Điều\s+(\d+[a-z]?)\.\s*(.*?)\s*$", re.IGNORECASE)
CHAPTER_RE = re.compile(r"^\s*Chương\s+([IVXLCDM]+)\s*$", re.IGNORECASE)
FOOTNOTE_START_RE = re.compile(
    r"^\s*\d+\s+(?:Điều này|Điều\s+\d+|Khoản\s+\d+|Luật|Nghị quyết)\b",
    re.IGNORECASE,
)
FOOTNOTE_MARK_RE = re.compile(
    r"(?<=[^\W\d_.)])\d{1,2}(?=[\s.,;:!?)]|$)|(?<=\))\d{1,2}(?=[\s.,;:!?)]|$)"
    r"|(?<=\.)\d{1,2}(?=\s*\(được bãi bỏ\))",
    re.UNICODE,
)
CLAUSE_RE = re.compile(r"^\s*(\d+)\.\s*(.*)$")
POINT_RE = re.compile(r"^\s*([a-zđ])\)\s*(.*)$", re.IGNORECASE)


def _normalize_lines(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text)
    lines = []
    for line in normalized.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if line and not re.fullmatch(r"\d+", line):
            lines.append(line)
    return lines


def _remove_footnotes_from_page(text: str) -> tuple[list[str], list[str]]:
    cleaned = []
    removed = []
    in_footnote = False
    for line in _normalize_lines(text):
        if FOOTNOTE_START_RE.match(line):
            in_footnote = True
        if in_footnote:
            removed.append(line)
        else:
            cleaned.append(line)
    return cleaned, removed


def clean_text(pages: list[str]) -> tuple[str, dict[str, Any]]:
    """Làm sạch từng trang và trả về nhật ký các vị trí đã loại bỏ."""
    clean_lines: list[str] = []
    removed_lines: list[str] = []
    for page in pages:
        page_lines, page_removed = _remove_footnotes_from_page(page)
        clean_lines.extend(page_lines)
        removed_lines.extend(page_removed)

    text = "\n".join(clean_lines)
    examples = []
    marker_count = 0

    def remove_marker(match: re.Match[str]) -> str:
        nonlocal marker_count
        prefix = text[max(0, match.start() - 24) : match.start()]
        if re.search(r"[A-Z]{2}$", prefix):
            return match.group(0)
        marker_count += 1
        if len(examples) < 10:
            left = max(0, match.start() - 24)
            right = min(len(text), match.end() + 24)
            before = text[left:right]
            marker_start = match.start() - left
            after = before[:marker_start] + before[marker_start + len(match.group(0)) :]
            examples.append({"before": before, "after": after})
        return ""

    # Gỡ các số tham chiếu dính sau chữ hoặc dấu đóng ngoặc, không đụng số trong mã luật.
    text = FOOTNOTE_MARK_RE.sub(remove_marker, text)
    text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, {
        "footnote_lines_removed": len(removed_lines),
        "footnote_marker_positions_removed": marker_count,
        "footnote_lines_examples": removed_lines[:10],
        "marker_examples": examples,
    }


def extract_pdf_text(pdf_path: Path) -> list[str]:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy PDF đầu vào: {pdf_path}")
    with pymupdf.open(pdf_path) as document:
        return [page.get_text() for page in document]


def parse_articles(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    articles: list[dict[str, Any]] = []
    warnings: list[str] = []
    chapter = ""
    chapter_title = ""
    current: dict[str, Any] | None = None

    for line in text.splitlines():
        chapter_match = CHAPTER_RE.match(line)
        if chapter_match:
            chapter = chapter_match.group(1).upper()
            chapter_title = ""
            continue
        if chapter and not chapter_title and line.strip():
            chapter_title = line.strip()
            continue

        article_match = ARTICLE_RE.match(line)
        if article_match:
            if current is not None:
                _finish_article(current)
            current = {
                "dieu": article_match.group(1).lower(),
                "title": article_match.group(2).strip(),
                "chuong": f"{chapter} {chapter_title}".strip(),
                "_lines": [],
            }
            articles.append(current)
        elif current is not None:
            current["_lines"].append(line.strip())

    if current is not None:
        _finish_article(current)

    seen = set()
    for article in articles:
        number = article["dieu"]
        if number in seen:
            warnings.append(f"Trùng số Điều: {number}")
        seen.add(number)
        if not article["text"]:
            warnings.append(f"Điều {number} không có nội dung")

    numeric_articles = []
    for article in articles:
        match = re.fullmatch(r"(\d+)[a-z]?", article["dieu"])
        if match:
            numeric_articles.append(int(match.group(1)))
    unique_numbers = sorted(set(numeric_articles))
    for previous, following in zip(unique_numbers, unique_numbers[1:]):
        if following > previous + 1:
            warnings.append(f"Nhảy số Điều từ {previous} đến {following}")
    return articles, warnings


def _finish_article(article: dict[str, Any]) -> None:
    lines = [line for line in article.pop("_lines") if line]
    article_text = " ".join(lines).strip()
    article["text"] = article_text
    if not article_text and "được bãi bỏ" in article["title"].lower():
        article["text"] = article["title"]
    clauses: list[dict[str, Any]] = []
    current_clause: dict[str, Any] | None = None
    current_point: dict[str, str] | None = None

    for line in lines:
        clause_match = CLAUSE_RE.match(line)
        point_match = POINT_RE.match(line)
        if clause_match:
            current_clause = {"so": clause_match.group(1), "text": clause_match.group(2).strip(), "diem": []}
            clauses.append(current_clause)
            current_point = None
        elif point_match and current_clause is not None:
            point = {"so": point_match.group(1).lower(), "text": point_match.group(2).strip()}
            current_clause["diem"].append(point)
            current_point = point
        elif current_point is not None:
            current_point["text"] = f"{current_point['text']} {line}".strip()
        elif current_clause is not None:
            current_clause["text"] = f"{current_clause['text']} {line}".strip()
    article["khoan"] = clauses


def preprocess(
    pdf_path: Path = config.RAW_PDF,
    output_dir: Path = config.PROCESSED_DIR,
) -> dict[str, Any]:
    pages = extract_pdf_text(pdf_path)
    cleaned_text, clean_log = clean_text(pages)
    articles, warnings = parse_articles(cleaned_text)
    if not articles:
        raise ValueError(f"Không trích xuất được Điều nào từ PDF: {pdf_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "text_clean.txt").write_text(cleaned_text + "\n", encoding="utf-8")
    with (output_dir / "articles.jsonl").open("w", encoding="utf-8") as file:
        for article in articles:
            file.write(json.dumps(article, ensure_ascii=False) + "\n")

    log = {
        **clean_log,
        "article_count": len(articles),
        "warnings": warnings,
        "source_pdf": str(pdf_path.relative_to(config.ROOT_DIR))
        if pdf_path.is_relative_to(config.ROOT_DIR)
        else pdf_path.name,
    }
    (output_dir / "preprocess_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return log


def main() -> None:
    log = preprocess()
    print(f"Đã xử lý {log['article_count']} Điều.")
    print(f"Đã bỏ {log['footnote_lines_removed']} dòng chú thích cuối trang.")
    print(f"Đã gỡ {log['footnote_marker_positions_removed']} số chú thích dính vào chữ.")
    for warning in log["warnings"]:
        print(f"Cảnh báo: {warning}")


if __name__ == "__main__":
    main()
