import json

import pytest

from data.src.load_data import load_episodes, write_documents


def _episode(path, title, text="Host: Hello"):
    path.write_text(json.dumps({"episode": title, "text": text}), encoding="utf-8")


def test_load_episodes_reads_json_and_sorts_stable_ids(tmp_path):
    _episode(tmp_path / "EP-02.json", "Second")
    _episode(tmp_path / "EP-01.json", "First")

    documents = load_episodes(tmp_path, episodes=2)

    assert [(item["doc_id"], item["title"]) for item in documents] == [
        ("ep_001", "First"),
        ("ep_002", "Second"),
    ]
    assert documents[0]["text"].startswith("Host:")
    output = tmp_path / "out" / "documents.jsonl"
    write_documents(documents, output)
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2


def test_load_episodes_validates_input_count_and_schema(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_episodes(tmp_path, episodes=1)
    _episode(tmp_path / "EP-01.json", "First", "")
    with pytest.raises(ValueError, match="non-empty transcript"):
        load_episodes(tmp_path, episodes=1)


def test_load_episodes_accepts_utf8_bom(tmp_path):
    path = tmp_path / "EP-01.json"
    path.write_text(
        "\ufeff" + json.dumps({"episode": "First", "text": "Host: Hello."}),
        encoding="utf-8",
    )
    assert load_episodes(tmp_path, episodes=1)[0]["title"] == "First"
