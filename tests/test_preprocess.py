import json

from data.src.preprocess import clean_text, preprocess


def test_clean_text_preserves_speaker_labels_and_normalizes_whitespace_and_quotes():
    text = "Host:\u00a0 “Hello”\r\n\r\n\r\nGuest:\tIt’s fine.\x00"

    cleaned, removed = clean_text(text)

    assert cleaned == 'Host: "Hello"\n\nGuest: It\'s fine.'
    assert removed == 1


def test_preprocess_updates_document_counts_and_writes_log(tmp_path):
    source = tmp_path / "documents.jsonl"
    source.write_text(
        json.dumps(
            {
                "doc_id": "ep_001",
                "title": "Example",
                "text": "Host:  Hello.\n\n\nGuest: Welcome.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "processed"

    result = preprocess(source, output)

    saved = json.loads((output / "documents.jsonl").read_text(encoding="utf-8"))
    assert saved["text"] == "Host: Hello.\n\nGuest: Welcome."
    assert saved["n_chars"] == len(saved["text"])
    assert result["document_count"] == 1
    assert json.loads((output / "preprocess_log.json").read_text())["blank_lines_removed"] == 1
