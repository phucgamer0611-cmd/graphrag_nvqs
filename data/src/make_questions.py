"""Sinh câu hỏi gợi ý riêng để nhóm duyệt trước khi đánh giá."""

import csv
from pathlib import Path

import ollama

import config
from data.src.eda import load_articles


def make_questions(output_path: Path = config.CHUNK_EVAL_DIR / "questions_suggested.csv") -> int:
    client = ollama.Client(host=config.OLLAMA_HOST)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suggestions = []
    for article in load_articles():
        prompt = (
            "Viết một câu hỏi tự nhiên bằng tiếng Việt, chỉ dựa trên nội dung Điều luật sau. "
            "Câu hỏi phải có thể trả lời từ Điều này. Chỉ trả về một câu hỏi, không thêm giải thích.\n\n"
            f"Điều {article['dieu']}. {article['title']}\n{article['text']}"
        )
        response = client.generate(
            model=config.GENERATION_MODEL,
            prompt=prompt,
            options={"temperature": 0.2},
        )
        question = response.response.strip().strip('"“”')
        if not question or "\n" in question:
            raise RuntimeError(f"Mô hình không sinh được một câu hỏi hợp lệ cho Điều {article['dieu']}.")
        suggestions.append({"question": question, "article_id": article["dieu"]})

    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["question", "article_id"])
        writer.writeheader()
        writer.writerows(suggestions)
    return len(suggestions)


def main() -> None:
    count = make_questions()
    print(f"Đã ghi {count} câu hỏi gợi ý vào {config.CHUNK_EVAL_DIR / 'questions_suggested.csv'}.")
    print("Nhóm cần duyệt thủ công và chép câu đã chọn vào questions.csv trước khi đánh giá.")


if __name__ == "__main__":
    main()
