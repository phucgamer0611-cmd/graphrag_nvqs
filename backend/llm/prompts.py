"""Mẫu chỉ dẫn cho trích xuất đồ thị và hỏi đáp."""

ENTITY_TYPES = (
    "cơ quan hoặc tổ chức",
    "nhóm đối tượng",
    "hành vi",
    "quyền",
    "nghĩa vụ",
    "thủ tục",
    "thời hạn",
    "chế độ chính sách",
    "điều khoản",
)


def extraction_system_prompt(language: str = "Vietnamese") -> str:
    types = ", ".join(ENTITY_TYPES)
    return (
        "You extract a faithful knowledge graph from Vietnamese legal text. "
        "Return exactly one JSON object with keys entities and relationships. "
        f"Entity types may include: {types}. "
        "Every entity must have name copied verbatim from the source, type, and description. "
        "Every relationship must have source and target names matching entities, a description, "
        "and strength as an integer from 1 to 10. "
        f"Write every description in {language}. Do not infer facts not stated in the source. "
        "Use empty arrays when nothing can be extracted."
    )


def extraction_user_prompt(
    chunk_text: str,
    *,
    existing_entities: list[str] | None = None,
    existing_relationships: list[dict[str, str]] | None = None,
) -> str:
    prior = ""
    if existing_entities or existing_relationships:
        prior = (
            "\nPreviously extracted entities: "
            + ", ".join(existing_entities or [])
            + "\nPreviously extracted relationships: "
            + "; ".join(
                f"{item.get('source', '')} -> {item.get('target', '')}: {item.get('description', '')}"
                for item in existing_relationships or []
            )
            + "\nReturn only additional entities and relationships that are explicitly supported by the text."
        )
    return f"Source text:\n{chunk_text}{prior}"


def extraction_messages(
    chunk_text: str,
    *,
    language: str = "Vietnamese",
    existing_entities: list[str] | None = None,
    existing_relationships: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": extraction_system_prompt(language)},
        {
            "role": "user",
            "content": extraction_user_prompt(
                chunk_text,
                existing_entities=existing_entities,
                existing_relationships=existing_relationships,
            ),
        },
    ]


def extraction_repair_messages(
    chunk_text: str,
    previous_response: str,
    validation_error: str,
    *,
    existing_entities: list[str] | None = None,
    existing_relationships: list[dict[str, str]] | None = None,
    language: str = "Vietnamese",
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Sửa kết quả trích xuất thành đúng một JSON object có entities và relationships. "
                "Mỗi entity cần name, type, description; mỗi relationship cần source, target, "
                "description, strength là số từ 1 đến 10. Chỉ giữ thông tin được văn bản hỗ trợ, "
                "không cắt cụt JSON và không thêm markdown. "
                f"Viết mô tả bằng {language}."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{extraction_user_prompt(chunk_text, existing_entities=existing_entities, existing_relationships=existing_relationships)}\n\n"
                f"Lỗi cần sửa: {validation_error}\n\n"
                f"Kết quả JSON cần sửa:\n{previous_response}"
            ),
        },
    ]


def final_answer_messages(question: str, context: str, language: str = "Vietnamese") -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                f"Trả lời câu hỏi bằng {language}, chỉ dựa trên ngữ cảnh được cung cấp. "
                "Nếu ngữ cảnh không đủ, hãy nêu rõ điều chưa xác định. Không bịa điều luật hoặc dữ kiện."
            ),
        },
        {"role": "user", "content": f"Câu hỏi:\n{question}\n\nNgữ cảnh:\n{context}"},
    ]


def map_summary_messages(question: str, context: str, language: str = "Vietnamese") -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Tìm các ý trong ngữ cảnh giúp trả lời câu hỏi. Trả JSON có khóa items, "
                "mỗi mục gồm summary, explanation, usefulness từ 0 đến 100. "
                f"Viết bằng {language}, không thêm thông tin ngoài ngữ cảnh."
            ),
        },
        {"role": "user", "content": f"Câu hỏi:\n{question}\n\nNgữ cảnh:\n{context}"},
    ]


def community_report_messages(context: str, language: str = "Vietnamese") -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Tóm tắt dữ liệu đồ thị trong một JSON object có title, summary, rating, findings. "
                "rating từ 0 đến 10. findings gồm 1 đến 5 mục, mỗi mục có summary và explanation. "
                f"Viết bằng {language}; chỉ dùng thực thể, quan hệ và văn bản nguồn được cung cấp."
            ),
        },
        {"role": "user", "content": context},
    ]


def community_report_repair_messages(
    context: str,
    previous_response: str,
    validation_error: str,
    language: str = "Vietnamese",
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Sửa câu trả lời thành đúng một JSON object có title, summary, rating, findings. "
                "rating phải từ 0 đến 10; findings phải là 1 đến 5 object, mỗi object có summary "
                "và explanation không rỗng. Giữ nguyên các thông tin được hỗ trợ, không bịa thêm. "
                f"Viết bằng {language}; chỉ xuất JSON, không thêm markdown hay lời giải thích."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Ngữ cảnh gốc:\n{context}\n\n"
                f"Lỗi định dạng cần sửa: {validation_error}\n\n"
                f"Câu trả lời cần sửa:\n{previous_response}"
            ),
        },
    ]
