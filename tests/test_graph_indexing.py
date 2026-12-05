import networkx as nx
import pytest

from backend.indexing.build_graph import merge_extractions, write_graph
from backend.indexing.communities import (
    Community,
    build_communities,
    communities_at_level,
    detect_communities,
    project_communities_at_level,
)
from backend.indexing.index_pipeline import (
    _embed_and_write_chunks,
    _extract_all,
    _resume_step,
    estimate_llm_calls,
    run_pipeline,
)
from backend.indexing.reports import (
    fit_community_context,
    generate_community_reports,
    validate_community_report,
)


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


def test_embedded_chunks_are_tagged_with_the_selected_source(monkeypatch):
    class Client:
        def __init__(self):
            self.rows = []

        def write_batch(self, query, rows, batch_size):
            self.rows.extend(rows)
            return len(rows)

    class Embedder:
        calls = 0

        def embed(self, texts):
            return [[0.1, 0.2] for _ in texts]

    monkeypatch.setattr("backend.indexing.index_pipeline.config.GRAPH_CHUNKS", "paper600")
    client = Client()
    result = _embed_and_write_chunks(
        client,
        Embedder(),
        [
            {
                "chunk_id": "paper-1",
                "text": "Nội dung",
                "dieu": "1",
                "khoan": "1",
            }
        ],
    )

    assert result == 1
    assert client.rows[0]["chunk_source"] == "paper600"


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
            "findings": [{"summary": "Ý 1", "explanation": "Có nguồn."}],
        }
    )
    assert report["rating"] == 7
    assert report["low_quality"] is False
    with pytest.raises(ValueError, match="1 đến 5"):
        validate_community_report(
            {"title": "T", "summary": "S", "rating": 2, "findings": []}
        )
    with pytest.raises(ValueError, match="1 đến 5"):
        validate_community_report(
            {
                "title": "T",
                "summary": "S",
                "rating": 2,
                "findings": [
                    {"summary": str(index), "explanation": "Có nguồn."}
                    for index in range(6)
                ],
            }
        )


class _ReportClient:
    def __init__(self, communities=None):
        self.communities = communities or [{"community_id": "c1", "level": 0, "title": "", "summary": ""}]
        self.queries = []
        self.writes = []

    def read_only_query(self, query, params=None):
        self.queries.append(query)
        if "RETURN community.community_id AS community_id" in query:
            return self.communities
        if "entity.key AS key" in query:
            return [{"key": "entity-1", "name": "Entity", "type": "luật", "description": "Dữ kiện"}]
        if "source.key AS source_key" in query:
            return []
        if "CHILD_OF" in query:
            return []
        return []

    def write_query(self, query, params=None):
        self.writes.append((query, params))
        return []


class _ReportLlm:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.messages.append(messages)
        self.calls += 1
        return next(self.responses)


def _report_json(findings):
    import json

    return json.dumps(
        {"title": "Cộng đồng", "summary": "Tóm tắt", "rating": 5, "findings": findings},
        ensure_ascii=False,
    )


def test_community_report_retries_invalid_findings_then_accepts_one():
    client = _ReportClient()
    llm = _ReportLlm(
        [
            _report_json([]),
            _report_json([{"summary": "Ý chính", "explanation": "Có căn cứ."}]),
        ]
    )

    result = generate_community_reports(client, llm)

    assert len(llm.messages) == 2
    assert "Sửa câu trả lời" in llm.messages[1][0]["content"]
    assert result["low_quality_report_count"] == 0
    assert client.writes[0][1]["low_quality"] is False
    assert not any("CHILD_OF" in query for query in client.queries)


def test_community_report_falls_back_after_two_format_retries():
    client = _ReportClient()
    llm = _ReportLlm([_report_json([]), _report_json([]), _report_json([])])

    result = generate_community_reports(client, llm)

    assert len(llm.messages) == 3
    assert result["low_quality_report_count"] == 1
    assert client.writes[0][1]["findings_json"] == "[]"
    assert client.writes[0][1]["low_quality"] is True
    assert "community.low_quality = $low_quality" in client.writes[0][0]


def test_communities_at_level_skips_child_relationship_query_for_single_level():
    class Client:
        def __init__(self):
            self.queries = []

        def read_only_query(self, query, params=None):
            self.queries.append(query)
            if "count(DISTINCT community.level)" in query:
                return [{"level_count": 1}]
            return [{"community_id": "c1", "level": 0}]

    client = Client()
    communities_at_level(client, 1)

    assert len(client.queries) == 2
    assert all("CHILD_OF" not in query for query in client.queries)


def test_estimator_counts_uncached_chunks_and_honors_resume_step(tmp_path):
    chunks = [{"chunk_id": "c1", "text": "Một đoạn văn."}]
    empty = estimate_llm_calls(chunks, cache_dir=tmp_path)
    assert empty["estimated_extraction_calls"] == 2
    assert empty["extraction_call_upper_bound"] == 6
    assert empty["estimated_report_calls"] == 10
    assert empty["estimated_total_calls"] == 12
    assert empty["report_call_upper_bound"] == 30
    assert empty["llm_call_upper_bound"] == 36
    resumed = estimate_llm_calls(chunks, from_step="reports", cache_dir=tmp_path)
    assert resumed["extraction_call_upper_bound"] == 0


def test_extraction_progress_logs_calls_and_remaining_estimate(tmp_path, capsys):
    class Llm:
        model = "qwen2.5:3b"

        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            return '{"entities": [], "relationships": []}'

    chunks = [{"chunk_id": f"chunk-{index}", "text": "Một đoạn."} for index in range(10)]
    llm = Llm()
    _extract_all(
        chunks,
        llm,
        tmp_path / "cache",
        tmp_path / "extractions.jsonl",
        tmp_path / "errors.jsonl",
        max_gleaning=0,
    )

    output = capsys.readouterr().out
    assert "Tiến độ chunk 10/10: LLM đã chạy 10" in output
    assert "trích xuất còn tối đa 0" in output


def test_extraction_refreshes_rows_without_a_matching_cache_key(tmp_path):
    class Llm:
        model = "qwen2.5:3b"

        def __init__(self):
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            return '{"entities": [{"name": "Mới", "type": "luật", "description": "Mới."}], "relationships": []}'

    output_path = tmp_path / "extractions.jsonl"
    output_path.write_text(
        '{"chunk_id":"c1","entities":[{"name":"Cũ"}],"relationships":[],"llm_calls":1}\n',
        encoding="utf-8",
    )
    llm = Llm()

    extractions, errors, calls, skipped = _extract_all(
        [{"chunk_id": "c1", "text": "Nội dung mới"}],
        llm,
        tmp_path / "cache",
        output_path,
        tmp_path / "errors.jsonl",
        max_gleaning=0,
    )

    assert errors == 0
    assert calls == 2
    assert skipped == 0
    assert llm.calls == 1
    assert extractions["c1"]["entities"][0]["name"] == "Mới"


def test_pipeline_resumes_at_last_completed_step_unless_source_changes(capsys):
    state = {
        "steps": {
            "chunks": {"done": True},
            "extract": {"done": True},
            "graph": {"done": True},
            "communities": {"done": True},
        }
    }

    assert _resume_step("chunks", state, source_changed=False) == "reports"
    assert _resume_step("chunks", state, source_changed=True) == "chunks"
    assert "tự tiếp tục từ bước này" in capsys.readouterr().out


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
        run_pipeline(estimate_only=False)


def test_estimate_only_does_not_require_confirmation_for_large_runs(monkeypatch):
    monkeypatch.setattr(
        "backend.indexing.index_pipeline.load_chunks",
        lambda: [{"chunk_id": str(index), "text": "Nội dung"} for index in range(100)],
    )

    estimate = run_pipeline(estimate_only=True)

    assert estimate["estimate"]["llm_call_upper_bound"] > 200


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
