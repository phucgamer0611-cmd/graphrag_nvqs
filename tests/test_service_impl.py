import json

from backend.service_impl import GraphRAGService


class FakeClient:
    def __init__(self):
        self.queries = []

    def read_only_query(self, query, params=None):
        self.queries.append(query)
        if "count(chunk) AS count" in query:
            return [{"count": 3}]
        if "SHOW VECTOR INDEXES" in query:
            return [{"state": "ONLINE"}]
        if "DISTINCT community.paper_level" in query:
            return [{"paper_level": 0}, {"paper_level": 1}]
        if "community.community_id AS community_id" in query:
            return [
                {
                    "community_id": "c0",
                    "paper_level": 0,
                    "title": "Product design",
                    "summary": "Guests discussed product design.",
                    "findings_json": "[]",
                }
            ]
        return []


class FakeModel:
    model = "qwen2.5:3b"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        if kwargs.get("json_mode"):
            return json.dumps(
                {
                    "items": [
                        {
                            "summary": "Design choices",
                            "explanation": "The hosts discussed trade-offs.",
                            "usefulness": 90,
                        }
                    ]
                }
            )
        return "The guests discussed design trade-offs."


def test_available_conditions_only_include_indexed_levels(monkeypatch):
    client = FakeClient()
    service = GraphRAGService(
        client=client,
        embedder=object(),
        llm_factory=FakeModel,
    )
    assert service.available_conditions() == ["normal", "ss", "c0", "c1"]


def test_normal_and_community_answers_follow_service_contract():
    client = FakeClient()
    service = GraphRAGService(
        client=client,
        embedder=object(),
        llm_factory=FakeModel,
    )
    normal = service.answer("normal", "How do guests approach product design?")
    community = service.answer("c0", "How do guests approach product design?")
    assert normal.condition == "normal"
    assert normal.question == "How do guests approach product design?"
    assert normal.ctx_tokens == 0
    assert normal.llm_calls == 1
    assert community.condition == "c0"
    assert community.llm_calls == 2
    assert community.context[0].kind == "community"


def test_unavailable_condition_returns_explicit_answer_error():
    service = GraphRAGService(
        client=FakeClient(),
        embedder=object(),
        llm_factory=FakeModel,
    )
    answer = service.answer("c3", "What themes recur?")
    assert answer.error == "Condition 'c3' is not available."
    assert answer.text == ""


def test_oversized_question_is_rejected_before_model_call(monkeypatch):
    service = GraphRAGService(
        client=FakeClient(),
        embedder=object(),
        llm_factory=FakeModel,
    )
    monkeypatch.setattr("backend.service_impl.config.CTX_TOKENS", 32)

    answer = service.answer("normal", "What patterns recur?")

    assert answer.error == "Question is too long for the configured model context window."
    assert answer.llm_calls == 0
