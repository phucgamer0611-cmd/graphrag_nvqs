import json

from backend.indexing.build_graph import merge_extractions, write_graph
from backend.indexing.index_pipeline import (
    _embed_and_write_chunks,
    _extract_all,
    estimate_indexing_time,
    estimate_llm_calls,
)


def test_merge_extractions_deduplicates_names_and_aggregates_relationships():
    graph_data = merge_extractions(
        {
            "ep_001_0001": {
                "entities": [
                    {
                        "name": "The Northstar Lab",
                        "type": "organization",
                        "description": "A research group.",
                    },
                    {"name": "Mina Park", "type": "person", "description": "An engineer."},
                ],
                "relationships": [
                    {
                        "source": "Mina Park",
                        "target": "The Northstar Lab",
                        "description": "works at",
                        "strength": 6,
                    }
                ],
            },
            "ep_001_0002": {
                "entities": [
                    {
                        "name": "Northstar Lab",
                        "type": "organization",
                        "description": "A technology team.",
                    },
                    {"name": "Mina Park", "type": "person", "description": "A guest."},
                ],
                "relationships": [
                    {
                        "source": "Northstar Lab",
                        "target": "Mina Park",
                        "description": "works at",
                        "strength": 4,
                    }
                ],
            },
        }
    )
    assert len(graph_data["entities"]) == 2
    lab = next(item for item in graph_data["entities"] if item["entity_id"] == "northstar lab")
    assert "A research group." in lab["description"]
    assert len(graph_data["mentions"]) == 4
    assert len(graph_data["relationships"]) == 1
    assert graph_data["relationships"][0]["weight"] == 10


def test_write_graph_uses_batches_and_schema_field_names():
    class Client:
        def __init__(self):
            self.writes = []

        def write_batch(self, query, rows, batch_size):
            self.writes.append((query, rows, batch_size))
            return len(rows)

    client = Client()
    result = write_graph(
        client,
        {
            "entities": [{"entity_id": "x"}],
            "mentions": [{"chunk_id": "c", "entity_id": "x"}],
            "relationships": [],
        },
        batch_size=10,
    )
    assert result == {"entities": 1, "mentions": 1, "relationships": 0}
    assert "Entity {entity_id:" in client.writes[0][0]
    assert all("UNWIND $rows" in query for query, _, _ in client.writes)


def test_embed_and_write_chunks_creates_documents_and_part_of_edges(tmp_path, monkeypatch):
    class Client:
        def __init__(self):
            self.writes = []

        def write_batch(self, query, rows, batch_size=500):
            self.writes.append((query, rows))
            return len(rows)

    class Embedder:
        calls = 1

        def embed(self, texts):
            return [[0.1, 0.2] for _ in texts]

    (tmp_path / "documents.jsonl").write_text(
        json.dumps({"doc_id": "ep_001", "title": "A podcast"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("backend.indexing.index_pipeline.config.PROCESSED_DIR", tmp_path)
    monkeypatch.setattr("backend.indexing.index_pipeline.config.EMBED_DIM", 2)
    client = Client()
    written = _embed_and_write_chunks(
        client,
        Embedder(),
        [
            {
                "chunk_id": "ep_001_0001",
                "doc_id": "ep_001",
                "index": 1,
                "text": "Podcast transcript",
                "n_tokens": 3,
                "char_start": 0,
                "char_end": 18,
            }
        ],
    )
    assert written == 1
    assert client.writes[0][1][0]["title"] == "A podcast"
    assert client.writes[1][1][0]["n_tokens"] == 3
    assert "PART_OF" in client.writes[1][0]
    assert "embedding" in client.writes[1][0]


def test_extraction_resumes_and_logs_total_call_estimates(tmp_path, capsys):
    class Model:
        model = "qwen2.5:3b"

        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            return '{"entities": [], "relationships": []}'

    chunks = [
        {"chunk_id": f"chunk-{index}", "text": "A short transcript segment."}
        for index in range(10)
    ]
    model = Model()
    extractions, calls, low_quality, skipped = _extract_all(
        chunks,
        model,
        tmp_path / "cache",
        tmp_path / "extractions.jsonl",
        max_gleaning=0,
    )
    assert len(extractions) == 10
    assert calls == 10
    assert low_quality == 0
    assert skipped == 0
    output = capsys.readouterr().out
    assert "Extraction progress 10/10: 10 LLM calls" in output
    assert "total calls remaining" in output


def test_estimator_uses_cache_and_measured_sample_timing(tmp_path):
    chunks = [{"chunk_id": f"c-{index}", "text": f"Transcript {index}"} for index in range(3)]
    estimate = estimate_llm_calls(chunks, max_gleaning=1, cache_dir=tmp_path)
    assert estimate["uncached_chunks"] == 3
    assert estimate["extraction_calls_best"] == 6
    assert estimate["extraction_calls_worst"] == 18

    sample_state = {
        "chunk_count": 3,
        "steps": {
            "chunks": {"seconds": 3, "embedding_requests": 1},
            "extract": {"seconds": 30, "llm_calls": 6},
            "communities": {"community_count": 6},
            "reports": {"seconds": 12, "report_count": 6, "llm_calls": 6},
        },
    }
    timed = estimate_indexing_time(chunks * 2, sample_state, cache_dir=tmp_path)
    assert timed["estimated_seconds"] == 90
    assert timed["estimated_hours"] > 0


def test_estimator_retains_extraction_timing_when_pilot_cache_is_reused(tmp_path):
    chunks = [{"chunk_id": f"full-{index}", "text": f"Transcript {index}"} for index in range(6)]
    sample_state = {
        "chunk_count": 3,
        "steps": {
            "chunks": {"seconds": 0.1, "embedding_requests": 0},
            "extract": {"seconds": 0.1, "llm_calls": 16},
            "communities": {"community_count": 22, "seconds": 1},
            "reports": {"seconds": 100, "report_count": 22, "llm_calls": 22},
        },
        "pilot_metrics": {
            "chunk_count": 3,
            "llm_calls": 38,
            "elapsed_seconds": 188.7,
            "measured_extraction_seconds_per_chunk": 28,
        },
    }

    estimate = estimate_indexing_time(chunks, sample_state, cache_dir=tmp_path)

    assert estimate["measured_extraction_seconds_per_chunk"] == 28
    assert estimate["completed_pilot_calls"] == 38
    assert estimate["estimated_seconds"] > 6 * 28
