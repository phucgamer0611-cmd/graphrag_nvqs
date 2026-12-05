"""Hợp đồng dịch vụ hỏi đáp dùng chung giữa giao diện và backend."""

from dataclasses import dataclass, field
from typing import Protocol

CONDITIONS = ("normal", "ss", "c0", "c1", "c2", "c3", "ts")


@dataclass
class ContextItem:
    kind: str
    ref_id: str
    title: str
    text: str
    score: float | None = None


@dataclass
class Answer:
    condition: str
    question: str
    text: str
    ctx_tokens: int
    llm_calls: int
    seconds: float
    context: list[ContextItem] = field(default_factory=list)
    error: str | None = None


class Service(Protocol):
    def available_conditions(self) -> list[str]: ...

    def answer(self, condition: str, question: str) -> Answer: ...

    def status(self) -> dict: ...


def get_service() -> Service:
    from backend.service_impl import create_service

    return create_service()
