"""Thống kê và trực quan hóa dữ liệu luật đã tiền xử lý."""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config

ARTICLE_RE = re.compile(r"Điều\s+\d+[a-z]?\s*\.?", re.IGNORECASE)
FOOTNOTE_RE = re.compile(r"(?:^|\n)\s*\d+\s+(?:Điều này|Luật số|Khoản \d+)\b", re.IGNORECASE)
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def load_articles(path: Path = config.PROCESSED_DIR / "articles.jsonl") -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Chưa có dữ liệu Điều tại {path}. Hãy chạy python -m data.src.preprocess.")
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _read_stopwords(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy danh sách stopword: {path}")
    return {line.strip().lower() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _keywords(articles: list[dict[str, Any]], stopwords: set[str], limit: int = 30) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    for article in articles:
        tokens = [token.lower() for token in TOKEN_RE.findall(article["text"])]
        retained = [token for token in tokens if token not in stopwords and len(token) > 1]
        counts.update(retained)
        counts.update(f"{left} {right}" for left, right in zip(retained, retained[1:]))
    return [{"term": term, "count": count} for term, count in counts.most_common(limit)]


def calculate_stats(
    articles: list[dict[str, Any]],
    chars_per_token: float = config.CHARS_PER_TOKEN,
    stopwords: set[str] | None = None,
) -> dict[str, Any]:
    if chars_per_token <= 0:
        raise ValueError("CHARS_PER_TOKEN phải lớn hơn 0.")
    if not articles:
        raise ValueError("Không có Điều để thống kê.")

    texts = [article.get("text", "") for article in articles]
    article_lengths = [len(text) for text in texts]
    clauses = [clause for article in articles for clause in article.get("khoan", [])]
    point_count = sum(len(clause.get("diem", [])) for clause in clauses)
    clause_lengths = [len(clause.get("text", "")) for clause in clauses]
    total_chars = sum(article_lengths)
    with_clauses = sum(bool(article.get("khoan")) for article in articles)
    clauses_with_points = sum(bool(clause.get("diem")) for clause in clauses)
    all_text = "\n".join(texts)
    nonletters = sum(not unicodedata.category(char).startswith("L") for char in all_text)
    unusual_articles = [
        article["dieu"]
        for article in articles
        if any(unicodedata.category(char).startswith("C") and not char.isspace() for char in article["text"])
    ]

    stats = {
        "total_chars": total_chars,
        "estimated_tokens": round(total_chars / chars_per_token),
        "chars_per_token": chars_per_token,
        "chapter_count": len({article["chuong"] for article in articles if article.get("chuong")}),
        "article_count": len(articles),
        "clause_count": len(clauses),
        "point_count": point_count,
        "article_length_chars": {
            "min": int(min(article_lengths)),
            "median": float(np.median(article_lengths)),
            "p90": float(np.percentile(article_lengths, 90)),
            "max": int(max(article_lengths)),
        },
        "articles_over_1500_chars": sum(length > 1500 for length in article_lengths),
        "article_lengths": [
            {"dieu": article["dieu"], "length": len(article.get("text", ""))}
            for article in articles
        ],
        "longest_articles": sorted(
            (
                {"dieu": article["dieu"], "title": article["title"], "length": len(article.get("text", ""))}
                for article in articles
            ),
            key=lambda item: (-item["length"], item["dieu"]),
        )[:10],
        "clauses_per_article": {
            "counts": [len(article.get("khoan", [])) for article in articles],
            "articles_with_clauses": with_clauses,
            "article_ratio_with_clauses": with_clauses / len(articles),
        },
        "clause_length_chars": {
            "min": int(min(clause_lengths, default=0)),
            "median": float(np.median(clause_lengths)) if clause_lengths else 0,
            "p90": float(np.percentile(clause_lengths, 90)) if clause_lengths else 0,
            "max": int(max(clause_lengths, default=0)),
            "over_400": sum(length > 400 for length in clause_lengths),
            "over_800": sum(length > 800 for length in clause_lengths),
            "over_1500": sum(length > 1500 for length in clause_lengths),
            "count": len(clause_lengths),
            "ratio_with_points": clauses_with_points / len(clauses) if clauses else 0,
        },
        "quality": {
            "articles_with_unusual_control_chars": unusual_articles,
            "articles_with_footnote_patterns": [
                article["dieu"] for article in articles if FOOTNOTE_RE.search(article.get("text", ""))
            ],
            "non_letter_character_ratio": nonletters / len(all_text) if all_text else 0,
        },
        "keywords": _keywords(articles, stopwords or set()),
    }
    return stats


def _write_figures(stats: dict[str, Any], figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    lengths = [item["length"] for item in stats["article_lengths"]]
    plt.figure(figsize=(8, 4))
    plt.hist(lengths, bins=15, color="#386cb0", edgecolor="white")
    plt.xlabel("Article length (characters)")
    plt.ylabel("Number of articles")
    plt.tight_layout()
    plt.savefig(figure_dir / "article_lengths.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.hist(stats["clauses_per_article"]["counts"], bins=range(0, max(stats["clauses_per_article"]["counts"]) + 2), color="#7fc97f", edgecolor="white")
    plt.xlabel("Clauses per article")
    plt.ylabel("Number of articles")
    plt.tight_layout()
    plt.savefig(figure_dir / "clauses_per_article.png", dpi=150)
    plt.close()

    keywords = stats["keywords"][:20]
    plt.figure(figsize=(10, 6))
    plt.barh([item["term"] for item in reversed(keywords)], [item["count"] for item in reversed(keywords)], color="#fdc086")
    plt.xlabel("Frequency")
    plt.tight_layout()
    plt.savefig(figure_dir / "keyword_frequency.png", dpi=150)
    plt.close()


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_report(stats: dict[str, Any]) -> str:
    length = stats["article_length_chars"]
    clauses = stats["clause_length_chars"]
    lines = [
        "# Báo cáo EDA",
        "",
        "## Quy mô dữ liệu",
        "",
        "| Chỉ số | Giá trị |",
        "| --- | ---: |",
        f"| Tổng ký tự trong nội dung Điều | {stats['total_chars']:,} |",
        f"| Token ước lượng, {stats['chars_per_token']} ký tự/token | {stats['estimated_tokens']:,} |",
        f"| Số Chương | {stats['chapter_count']} |",
        f"| Số Điều | {stats['article_count']} |",
        f"| Số khoản | {stats['clause_count']} |",
        f"| Số điểm | {stats['point_count']} |",
        "",
        "## Độ dài Điều",
        "",
        f"Nhỏ nhất {length['min']} ký tự, trung vị {length['median']:.1f}, "
        f"phân vị 90 là {length['p90']:.1f}, lớn nhất {length['max']}.",
        "",
        "| Điều dài nhất | Tên Điều | Ký tự |",
        "| --- | --- | ---: |",
    ]
    lines.extend(
        f"| {article['dieu']} | {article['title']} | {article['length']} |"
        for article in stats["longest_articles"]
    )
    lines.extend(
        [
            "",
            "## Khoản và điểm",
            "",
            f"Điều có khoản: {stats['clauses_per_article']['articles_with_clauses']} "
            f"({ _percent(stats['clauses_per_article']['article_ratio_with_clauses']) }).",
            f"Khoản có điểm: {_percent(clauses['ratio_with_points'])}.",
            "",
            "| Ngưỡng độ dài khoản | Số khoản vượt ngưỡng |",
            "| --- | ---: |",
            f"| 400 ký tự | {clauses['over_400']} |",
            f"| 800 ký tự | {clauses['over_800']} |",
            f"| 1500 ký tự | {clauses['over_1500']} |",
            "",
            "## Từ khóa phổ biến",
            "",
            "| Từ hoặc cụm từ | Tần suất |",
            "| --- | ---: |",
        ]
    )
    lines.extend(f"| {item['term']} | {item['count']} |" for item in stats["keywords"])
    lines.extend(
        [
            "",
            "## Chất lượng dữ liệu",
            "",
            f"Số Điều còn ký tự điều khiển lạ: {len(stats['quality']['articles_with_unusual_control_chars'])}.",
            f"Số Điều còn mẫu chú thích: {len(stats['quality']['articles_with_footnote_patterns'])}.",
            f"Tỷ lệ ký tự không phải chữ: {_percent(stats['quality']['non_letter_character_ratio'])}.",
            "",
            "## Nhận xét",
            "",
            f"{_percent(stats['articles_over_1500_chars'] / stats['article_count'])} số Điều dài hơn 1500 ký tự. "
            + (
                "Các Điều dài này cần được chia theo khoản."
                if stats["articles_over_1500_chars"]
                else "Không có Điều nào dài hơn 1500 ký tự theo ngưỡng đã đặt."
            ),
            f"Trong {stats['clause_count']} khoản, có {clauses['over_800']} khoản dài hơn 800 ký tự; "
            + (
                "nên kiểm tra khả năng chia nhỏ theo điểm."
                if clauses["over_800"]
                else "không có khoản nào vượt 800 ký tự."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def run_eda(
    articles_path: Path = config.PROCESSED_DIR / "articles.jsonl",
    output_dir: Path = config.EDA_DIR,
) -> dict[str, Any]:
    articles = load_articles(articles_path)
    stopwords = _read_stopwords(Path(__file__).with_name("vietnamese_stopwords.txt"))
    stats = calculate_stats(articles, stopwords=stopwords)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eda_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "eda_report.md").write_text(render_report(stats), encoding="utf-8")
    _write_figures(stats, output_dir / "figures")
    return stats


def main() -> None:
    stats = run_eda()
    print(f"Đã sinh thống kê cho {stats['article_count']} Điều tại {config.EDA_DIR}.")


if __name__ == "__main__":
    main()
