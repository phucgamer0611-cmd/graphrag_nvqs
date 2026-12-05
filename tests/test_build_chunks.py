import json

from data.src.build_chunks import build_outputs


def test_build_outputs_write_distinct_selected_and_paper_chunk_sets(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    documents_path = processed / "documents.jsonl"
    document = {
        "doc_id": "ep_001",
        "title": "Example",
        "text": ("Host: A sentence with some useful context. Guest: Another sentence follows. " * 50),
    }
    documents_path.write_text(json.dumps(document) + "\n", encoding="utf-8")
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps({"chunk_size": 30}), encoding="utf-8")

    outputs = build_outputs(
        paper_tokens=60,
        overlap_tokens=8,
        documents_path=documents_path,
        selection_path=selection_path,
        output_dir=processed,
    )

    assert len(outputs["chunks.jsonl"]) > len(outputs["chunks_paper60.jsonl"])
    normal_rows = [json.loads(line) for line in (processed / "chunks.jsonl").read_text().splitlines()]
    paper_rows = [
        json.loads(line)
        for line in (processed / "chunks_paper60.jsonl").read_text().splitlines()
    ]
    assert len(normal_rows) == len(outputs["chunks.jsonl"])
    assert len(paper_rows) == len(outputs["chunks_paper60.jsonl"])
    assert normal_rows[0]["chunk_id"] == "ep_001_0001"
