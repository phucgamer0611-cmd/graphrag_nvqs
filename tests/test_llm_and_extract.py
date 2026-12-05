import json

import httpx
import pytest

from backend.indexing.extract import extract_chunk, normalize_entity_key, parse_json_object
from backend.llm.ollama_client import OllamaClient
from backend.llm.prompts import extraction_messages


class FakeResponse:
    def __init__(self, content):
        self.message = type("Message", (), {"content": content})()


class FakeOllama:
    def __init__(self, responses):
        self.responses = list(responses)
        self.arguments = []

    def chat(self, **kwargs):
        self.arguments.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return FakeResponse(response)


def _payload(entities=None, relationships=None):
    return json.dumps(
        {"entities": entities or [], "relationships": relationships or []},
        ensure_ascii=False,
    )


def test_ollama_client_requests_json_mode_and_disables_thinking():
    fake = FakeOllama(['{"ok": true}'])
    client = OllamaClient(model="local-model", client=fake, max_retries=0)
    assert client.chat([{"role": "user", "content": "test"}], json_mode=True) == '{"ok": true}'
    assert client.calls == 1
    assert fake.arguments[0]["format"] == "json"
    assert fake.arguments[0]["think"] is False


def test_ollama_client_retries_transient_errors_and_counts_attempts(monkeypatch):
    fake = FakeOllama([httpx.ConnectError("offline"), "ok"])
    monkeypatch.setattr("backend.llm.ollama_client.time.sleep", lambda _: None)
    client = OllamaClient(client=fake, max_retries=1, retry_delay=0)
    assert client.chat([{"role": "user", "content": "test"}]) == "ok"
    assert client.calls == 2


def test_ollama_client_surfaces_network_failure_after_retry_limit(monkeypatch):
    fake = FakeOllama([httpx.ConnectError("offline")])
    monkeypatch.setattr("backend.llm.ollama_client.time.sleep", lambda _: None)
    client = OllamaClient(client=fake, max_retries=0)
    with pytest.raises(RuntimeError, match="Không gọi được Ollama"):
        client.chat([{"role": "user", "content": "test"}])
    assert client.calls == 1


def test_parse_json_object_handles_fences_trailing_commas_and_surrounding_text():
    parsed = parse_json_object('prefix ```json\n{"entities": [], "relationships": [],}\n``` suffix')
    assert parsed == {"entities": [], "relationships": []}
    with pytest.raises(ValueError, match="Không phân tích được"):
        parse_json_object("not json")


def test_normalize_entity_key_uses_nfc_whitespace_and_lowercase():
    assert normalize_entity_key("  HỘI   ĐỒNG ") == normalize_entity_key("hội đồng")
    with pytest.raises(ValueError, match="không được để trống"):
        normalize_entity_key("   ")


def test_extraction_prompt_uses_requested_language_and_legal_entity_types():
    messages = extraction_messages("Văn bản luật", language="Vietnamese")
    assert "Vietnamese" in messages[0]["content"]
    assert "nghĩa vụ" in messages[0]["content"]
    assert "Văn bản luật" in messages[1]["content"]


def test_extract_chunk_gleans_additions_then_stops_and_caches(tmp_path):
    first = _payload(
        entities=[
            {"name": "  Hội đồng  ", "type": "cơ quan", "description": "Thực hiện nhiệm vụ."},
            {"name": "Hội đồng", "type": "cơ quan", "description": "Bản lặp."},
            {"name": "Công dân", "type": "nhóm", "description": "Đối tượng."},
        ],
        relationships=[
            {
                "source": "Hội đồng",
                "target": "Công dân",
                "description": "tổ chức tuyển chọn",
                "strength": 8,
            }
        ],
    )
    second = _payload(
        entities=[
            {"name": "Hội đồng", "type": "cơ quan", "description": "Trùng."},
            {"name": "Ủy ban nhân dân", "type": "cơ quan", "description": "Cơ quan cấp tỉnh."},
        ]
    )
    fake = FakeOllama([first, second, _payload()])
    llm = OllamaClient(client=fake, max_retries=0)
    chunk = {"chunk_id": "d001-p1", "text": "Hội đồng tổ chức tuyển chọn công dân."}
    result = extract_chunk(chunk, llm, max_gleaning=2, cache_dir=tmp_path)
    assert [entity["key"] for entity in result["entities"]] == [
        "hội đồng",
        "công dân",
        "ủy ban nhân dân",
    ]
    assert result["relationships"][0]["strength"] == 8
    assert llm.calls == 3
    assert len(fake.arguments) == 3
    cached = extract_chunk(
        chunk,
        OllamaClient(client=FakeOllama([]), max_retries=0),
        max_gleaning=2,
        cache_dir=tmp_path,
    )
    assert cached == result


def test_extract_chunk_stops_after_empty_gleaning_and_rejects_bad_items(tmp_path):
    fake = FakeOllama([_payload(), _payload()])
    llm = OllamaClient(client=fake, max_retries=0)
    assert extract_chunk(
        {"chunk_id": "empty", "text": "Không có dữ kiện."},
        llm,
        max_gleaning=3,
        cache_dir=tmp_path,
    ) == {"entities": [], "relationships": []}
    assert llm.calls == 2
    invalid = '{"entities": [{"name": "", "type": "x"}], "relationships": []}'
    malformed = FakeOllama([invalid, invalid, invalid])
    with pytest.raises(ValueError, match="name và type"):
        extract_chunk(
            {"chunk_id": "bad", "text": "x"},
            OllamaClient(client=malformed, max_retries=0),
            max_gleaning=0,
            cache_dir=tmp_path,
        )
    assert len(malformed.arguments) == 3


def test_extract_chunk_repairs_invalid_json_before_caching(tmp_path):
    fake = FakeOllama(
        [
            "not json",
            _payload(entities=[{"name": "Công dân", "type": "nhóm", "description": "Người."}]),
        ]
    )
    llm = OllamaClient(client=fake, max_retries=0)

    result = extract_chunk(
        {"chunk_id": "repair", "text": "Công dân thực hiện nghĩa vụ."},
        llm,
        max_gleaning=0,
        cache_dir=tmp_path,
    )

    assert [entity["name"] for entity in result["entities"]] == ["Công dân"]
    assert llm.calls == 2
    assert "Sửa kết quả trích xuất" in fake.arguments[1]["messages"][0]["content"]


def test_extract_chunk_keeps_valid_entities_and_skips_malformed_relationships(tmp_path):
    payload = _payload(
        entities=[
            {"name": "Hội đồng", "type": "cơ quan", "description": "Cơ quan."},
            {"name": "Công dân", "type": "nhóm", "description": "Đối tượng."},
        ],
        relationships=[
            {"source": "Hội đồng", "target": "Công dân", "strength": 8},
            {
                "source": "Hội đồng",
                "target": "Công dân",
                "description": "tổ chức tuyển chọn",
                "strength": 8,
            },
        ],
    )
    llm = OllamaClient(client=FakeOllama([payload]), max_retries=0)

    result = extract_chunk(
        {"chunk_id": "partial", "text": "Hội đồng tổ chức tuyển chọn công dân."},
        llm,
        max_gleaning=0,
        cache_dir=tmp_path,
    )

    assert len(result["entities"]) == 2
    assert len(result["relationships"]) == 1
    assert result["skipped_relationship_count"] == 1
