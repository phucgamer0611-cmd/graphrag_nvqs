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
    assert fake.arguments[0]["options"]["num_ctx"] > 0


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
    with pytest.raises(ValueError, match="JSON"):
        parse_json_object("not json")


def test_normalize_entity_key_casefolds_punctuation_and_leading_article():
    assert normalize_entity_key("  The Foo! ") == "foo"
    assert normalize_entity_key("Ada Lovelace") == "ada lovelace"
    with pytest.raises(ValueError, match="empty"):
        normalize_entity_key(" !!! ")


def test_extraction_prompt_is_english_and_includes_required_example():
    messages = extraction_messages("A transcript about an engineer.")
    assert "podcast transcript" in messages[0]["content"]
    assert '"Ada Lovelace"' in messages[0]["content"]
    assert "A transcript about an engineer." in messages[1]["content"]


def test_extract_chunk_gleans_additions_then_stops_and_caches(tmp_path):
    first = _payload(
        entities=[
            {"name": "  The Platform  ", "type": "technology", "description": "A product."},
            {"name": "Platform", "type": "technology", "description": "Duplicate."},
            {"name": "Ava Chen", "type": "person", "description": "A host."},
        ],
        relationships=[
            {
                "source": "Ava Chen",
                "target": "The Platform",
                "description": "introduced",
                "strength": 8,
            }
        ],
    )
    second = _payload(
        entities=[
            {"name": "Ava Chen", "type": "person", "description": "Duplicate."},
            {"name": "Northstar Labs", "type": "organization", "description": "A company."},
        ]
    )
    fake = FakeOllama([first, second, _payload()])
    llm = OllamaClient(client=fake, max_retries=0)
    chunk = {"chunk_id": "ep_001_0001", "text": "Ava Chen introduced the Platform."}
    result = extract_chunk(chunk, llm, max_gleaning=2, cache_dir=tmp_path)
    assert [entity["entity_id"] for entity in result["entities"]] == [
        "platform",
        "ava chen",
        "northstar labs",
    ]
    assert result["relationships"][0]["strength"] == 8
    assert result["low_quality"] is False
    assert llm.calls == 3
    cached = extract_chunk(
        chunk,
        OllamaClient(client=FakeOllama([]), max_retries=0),
        max_gleaning=2,
        cache_dir=tmp_path,
    )
    assert cached == result


def test_extract_chunk_repairs_invalid_json_before_caching(tmp_path):
    entity = [{"name": "Morgan Lee", "type": "person", "description": "A guest."}]
    fake = FakeOllama(["not json", _payload(entities=entity)])
    llm = OllamaClient(client=fake, max_retries=0)
    result = extract_chunk(
        {"chunk_id": "repair", "text": "Morgan Lee joined the podcast."},
        llm,
        max_gleaning=0,
        cache_dir=tmp_path,
    )
    assert result["entities"][0]["name"] == "Morgan Lee"
    assert result["low_quality"] is False
    assert llm.calls == 2
    assert "Repair the extraction" in fake.arguments[1]["messages"][0]["content"]


def test_extract_chunk_keeps_valid_entities_and_marks_low_quality_after_retries(tmp_path):
    payload = '{"entities": [{"name": "Alex Rivera", "type": "person", "description": "Host."}, {"name": "", "type": ""}], "relationships": []}'
    fake = FakeOllama([payload, payload, payload])
    result = extract_chunk(
        {"chunk_id": "partial", "text": "Alex Rivera hosted the show."},
        OllamaClient(client=fake, max_retries=0),
        max_gleaning=0,
        cache_dir=tmp_path,
    )
    assert [item["name"] for item in result["entities"]] == ["Alex Rivera"]
    assert result["low_quality"] is True
    assert len(result["validation_errors"]) == 1
    assert len(fake.arguments) == 3


def test_extract_chunk_drops_relationship_with_unknown_endpoint(tmp_path):
    payload = _payload(
        entities=[{"name": "Alex Rivera", "type": "person", "description": "Host."}],
        relationships=[
            {
                "source": "Alex Rivera",
                "target": "Unknown Device",
                "description": "used",
                "strength": 5,
            }
        ],
    )
    fake = FakeOllama([payload, payload, payload])
    result = extract_chunk(
        {"chunk_id": "dangling", "text": "Alex Rivera used a device."},
        OllamaClient(client=fake, max_retries=0),
        max_gleaning=0,
        cache_dir=tmp_path,
    )
    assert result["entities"]
    assert result["relationships"] == []
    assert result["skipped_relationship_count"] == 1
    assert result["low_quality"] is True


def test_extract_chunk_returns_low_quality_on_unrecoverable_json(tmp_path):
    fake = FakeOllama(["invalid"] * 3)
    result = extract_chunk(
        {"chunk_id": "broken", "text": "Transcript."},
        OllamaClient(client=fake, max_retries=0),
        max_gleaning=0,
        cache_dir=tmp_path,
    )
    assert result["entities"] == []
    assert result["relationships"] == []
    assert result["low_quality"] is True
    assert len(fake.arguments) == 3
