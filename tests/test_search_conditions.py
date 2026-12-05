import json

import numpy as np

from backend.search.conditions import (
    _map_batch,
    map_reduce_answer,
    normal_answer,
    ss_answer,
)


class FakeModel:
    model = "qwen2.5:3b"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.messages = []

    def chat(self, messages, **kwargs):
        self.calls += 1
        self.messages.append(messages)
        return self.responses.pop(0)


def test_map_reduce_ranks_useful_items_and_returns_context_metadata():
    model = FakeModel(
        [
            json.dumps(
                {
                    "items": [
                        {
                            "summary": "A lower-priority point",
                            "explanation": "Its supporting detail.",
                            "usefulness": 20,
                        },
                        {
                            "summary": "A central point",
                            "explanation": "Its key evidence.",
                            "usefulness": 95,
                        },
                    ]
                }
            ),
            "The podcast presents several perspectives.",
        ]
    )
    answer = map_reduce_answer(
        "c0",
        "How do recurring themes connect the guests' perspectives?",
        [
            {
                "community_id": "community-a",
                "title": "Product choices",
                "summary": "The hosts discuss design.",
                "findings_json": "[]",
            }
        ],
        model,
        context_budget=2000,
        seed=42,
    )
    assert answer.condition == "c0"
    assert answer.text.startswith("The podcast")
    assert answer.llm_calls == 2
    assert answer.ctx_tokens > 0
    assert answer.context[0].title == "A central point"
    assert answer.context[0].ref_id == "community-a"
    assert answer.context[0].score == 95


def test_normal_condition_uses_model_knowledge_without_retrieval():
    model = FakeModel(["The answer uses the model's internal knowledge."])

    answer = normal_answer("What is a recurring theme?", model)

    assert answer.ctx_tokens == 0
    assert answer.context == []
    assert answer.llm_calls == 1
    assert "internal knowledge only" in model.messages[0][0]["content"]
    assert "Context:" not in model.messages[0][1]["content"]


def test_map_output_retries_bad_json_with_format_repair():
    model = FakeModel(
        [
            "not JSON",
            json.dumps(
                {
                    "items": [
                        {
                            "summary": "Theme",
                            "explanation": "Supported by the report.",
                            "usefulness": 80,
                        }
                    ]
                }
            ),
        ]
    )
    items, low_quality = _map_batch(
        "What patterns recur?",
        [{"community_id": "c1", "title": "Themes", "summary": "Several."}],
        model,
    )
    assert len(items) == 1
    assert low_quality == 0
    assert model.calls == 2
    assert "Repair the response" in model.messages[1][0]["content"]


def test_ss_uses_vector_search_and_packs_chunk_context():
    class Client:
        def __init__(self):
            self.query = None

        def read_only_query(self, query, params):
            self.query = (query, params)
            return [
                {
                    "chunk_id": "ep_001_0001",
                    "text": "A guest discussed product design.",
                    "title": "Episode one",
                    "score": 0.9,
                }
            ]

    class Embedder:
        calls = 0

        def embed(self, texts):
            self.calls += 1
            assert texts == ["How did the guest approach design?"]
            return np.array([[0.1, 0.2]], dtype=np.float32)

    client = Client()
    model = FakeModel(["The guest discussed product design."])
    answer = ss_answer(
        "How did the guest approach design?",
        client,
        Embedder(),
        model,
        context_budget=100,
    )
    assert "vector.queryNodes" in client.query[0]
    assert client.query[1]["top_k"] == 30
    assert answer.condition == "ss"
    assert answer.context[0].ref_id == "ep_001_0001"
    assert answer.ctx_tokens <= 100
    assert answer.llm_calls == 2
