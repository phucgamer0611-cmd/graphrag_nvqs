import networkx as nx
import pytest

from backend.indexing.build_graph import merge_extractions, write_graph
from backend.indexing.communities import (
    Community,
    build_communities,
    detect_communities,
    project_communities_at_level,
)
from backend.indexing.index_pipeline import estimate_llm_calls, run_pipeline
from backend.indexing.reports import fit_community_context, validate_community_report


def test_merge_extractions_deduplicates_entities_and_sums_relationships():
    graph_data = merge_extractions(
        {
            "chunk-1": {
                "entities": [
                    {"name": "Ủy ban nhân dân", "type": "cơ quan", "description": "Cấp tỉnh."},
                    {"name": "Công dân", "type": "nhóm", "description": "Người thực hiện."},
                ],
                "relationships": [
                    {
                        "source": "Ủy ban nhân dân",
                        "target": "Công dân",
                        "description": "gọi nhập ngũ",
                        "strength": 6,
                    }
                ],
            },
            "chunk-2": {
                "entities": [
                    {"name": " Ủy ban   nhân dân ", "type": "cơ quan", "description": "Cơ quan cấp tỉnh."},
                    {"name": "Công dân", "type": "đối tượng", "description": "Công dân trong độ tuổi."},
                ],
                "relationships": [
                    {
                        "source": "công dân",
                        "target": "ủy ban nhân dân",
                        "description": "gọi nhập ngũ",
                        "strength": 4,
                    }
                ],
            },
        }
    )
    entity = next(item for item in graph_data["entities"] if item["key"] == "ủy ban nhân dân")
    assert entity["type"] == "cơ quan"
    assert "Cấp tỉnh." in entity["description"]
    assert len(graph_data["entities"]) == 2
    assert len(graph_data["mentions"]) == 4
    assert len(graph_data["relationships"]) == 1
    assert graph_data["relationships"][0]["weight"] == 10
    assert "gọi nhập ngũ" in graph_data["relationships"][0]["description"]


def test_write_graph_uses_unwind_batches():
    class Client:
        def __init__(self):
            self.writes = []

        def write_batch(self, query, rows, batch_size):
            self.writes.append((query, rows, batch_size))
            return len(rows)

    client = Client()
    result = write_graph(
        client,
        {"entities": [{"key": "x"}], "mentions": [], "relationships": []},
        batch_size=10,
    )
    assert result == {"entities": 1, "mentions": 0, "relationships": 0}
    assert all("UNWIND $rows" in query for query, _, _ in client.writes)


def test_recursive_communities_split_large_sets_and_project_leaf_membership():
    graph = nx.path_graph([f"e{index}" for index in range(16)])

    def partitioner(current_graph, nodes):
        nodes = sorted(nodes)
        if len(nodes) == 16:
            return [nodes]
        midpoint = len(nodes) // 2
        return [nodes[:midpoint], nodes[midpoint:]]

    communities = detect_communities(
        graph,
        max_community_size=2,
        max_levels=4,
        partitioner=partitioner,
    )
    assert any(community.level == 3 for community in communities)
    assert max(len(community.entity_keys) for community in communities if community.level == 3) <= 2
    projected = project_communities_at_level(communities, 3)
    assert all(community.level == 3 for community in projected)
    assert {node for community in projected for node in community.entity_keys} == set(graph.nodes)


def test_community_detection_respects_max_levels_and_balances_stalled_split():
    graph = nx.complete_graph([f"x{index}" for index in range(7)])
    communities = detect_communities(
        graph,
        max_community_size=2,
        max_levels=2,
        partitioner=lambda current_graph, nodes: [nodes],
    )
    assert max(community.level for community in communities) == 1
    assert any("balanced-fallback" in community.algorithm for community in communities)


def test_communities_at_level_builds_graph_and_persists_hierarchy():
    class Client:
        def __init__(self):
            self.batches = []
            self.queries = []

        def read_only_query(self, query, params=None):
            self.queries.append(query)
            if "RELATED" in query:
                return [{"source": "a", "target": "b", "weight": 2}]
            return [{"key": "a"}, {"key": "b"}]

        def write_query(self, query, params=None):
            self.queries.append(query)
            return []

        def write_batch(self, query, rows, batch_size=500):
            self.batches.append((query, rows))
            return len(rows)

    client = Client()
    result = build_communities(client, max_community_size=2, max_levels=2)
    assert result["entity_count"] == 2
    assert result["relationship_count"] == 1
    assert len(client.batches) == 3
    assert any("IN_COMMUNITY" in query for query, _ in client.batches)
    assert all("UNWIND $rows" in query for query, _ in client.batches)


def test_community_report_context_obeys_budget_and_report_schema():
    entities = [
        {"key": "a", "name": "A", "type": "cơ quan", "description": "mô tả " * 20},
        {"key": "b", "name": "B", "type": "nhóm", "description": "thông tin " * 20},
    ]
    relationships = [
        {"source_key": "a", "target_key": "b", "source": "A", "target": "B", "description": "liên quan " * 20}
    ]
    context, token_count = fit_community_context(
        entities,
        relationships,
        [{"title": "Báo cáo con", "summary": "Tóm tắt."}],
        ctx_tokens=30,
        chars_per_token=2,
    )
    assert len(context) <= 60
    assert token_count <= 30
    report = validate_community_report(
        {
            "title": "Tuyển chọn",
            "summary": "Mô tả dựa trên luật.",
            "rating": 7,
            "findings": [
                {"summary": f"Ý {index}", "explanation": "Có nguồn."}
                for index in range(3)
            ],
        }
    )
    assert report["rating"] == 7
    with pytest.raises(ValueError, match="3 đến 5"):
        validate_community_report(
            {"title": "T", "summary": "S", "rating": 2, "findings": []}
        )


def test_estimator_counts_uncached_chunks_and_honors_resume_step(tmp_path):
    chunks = [{"chunk_id": "c1", "text": "Một đoạn văn."}]
    empty = estimate_llm_calls(chunks, cache_dir=tmp_path)
    assert empty["extraction_call_upper_bound"] == 2
    assert empty["estimated_report_calls"] == 10
    assert empty["estimated_total_calls"] == 12
    resumed = estimate_llm_calls(chunks, from_step="reports", cache_dir=tmp_path)
    assert resumed["extraction_call_upper_bound"] == 0


def test_estimate_only_prints_before_service_initialization(monkeypatch, capsys):
    monkeypatch.setattr(
        "backend.indexing.index_pipeline.load_chunks",
        lambda: [{"chunk_id": "one", "text": "Nội dung"}],
    )
    result = run_pipeline(limit_chunks=1, estimate_only=True)
    output = capsys.readouterr().out
    assert "Ước lượng lượt gọi LLM trước khi chạy" in output
    assert result["chunk_count"] == 1


def test_pipeline_requires_confirmation_above_two_hundred_calls(monkeypatch):
    monkeypatch.setattr(
        "backend.indexing.index_pipeline.load_chunks",
        lambda: [{"chunk_id": str(index), "text": "Nội dung"} for index in range(100)],
    )
    with pytest.raises(ValueError, match="vượt 200"):
        run_pipeline(estimate_only=True)


def test_resume_from_later_step_requires_previous_extraction_files(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.indexing.index_pipeline.load_chunks", lambda: [{"chunk_id": "a", "text": "A"}])
    monkeypatch.setattr("backend.indexing.index_pipeline.config.PROCESSED_DIR", tmp_path)
    monkeypatch.setattr("backend.indexing.index_pipeline.config.GRAPH_CACHE_DIR", tmp_path / "cache")
    with pytest.raises(FileNotFoundError, match="Chưa có tệp trạng thái"):
        run_pipeline(from_step="graph", estimate_only=False, client=object())


def test_community_projection_keeps_shallow_terminal_communities():
    communities = [
        Community("parent", 0, ("a", "b"), None, "Leiden"),
        Community("child", 1, ("a",), "parent", "Leiden"),
        Community("shallow", 0, ("c",), None, "Leiden"),
    ]
    projected = project_communities_at_level(communities, 1)
    assert {community.community_id for community in projected} == {"child", "shallow"}
