"""Dịch vụ giả, dùng để kiểm tra giao diện mà không cần Neo4j."""

import time

from backend.service import CONDITIONS, Answer, ContextItem

CONDITION_LABELS = {
    "normal": "Truy xuất thông thường",
    "ss": "Tóm tắt cộng đồng",
    "c0": "C0",
    "c1": "C1",
    "c2": "C2",
    "c3": "C3",
    "ts": "Tìm kiếm theo chủ đề",
}


class FakeService:
    def available_conditions(self) -> list[str]:
        return list(CONDITIONS)

    def answer(self, condition: str, question: str) -> Answer:
        if condition not in CONDITIONS:
            raise ValueError(f"Điều kiện không hợp lệ: {condition}")
        started = time.perf_counter()
        time.sleep(0.03)
        context = ContextItem(
            kind="source_text",
            ref_id=f"fake-{condition}",
            title=f"Ngữ cảnh minh họa, {CONDITION_LABELS[condition]}",
            text="Đây là ngữ cảnh giả lập để kiểm tra cách giao diện trình bày câu trả lời.",
            score=0.9,
        )
        return Answer(
            condition=condition,
            question=question,
            text=f"[Dữ liệu minh họa] Câu trả lời cho “{question}” ở điều kiện {CONDITION_LABELS[condition]}.",
            ctx_tokens=24,
            llm_calls=1,
            seconds=time.perf_counter() - started,
            context=[context],
        )

    def status(self) -> dict:
        return {"neo4j": "down", "ollama": "down", "index": "missing"}
