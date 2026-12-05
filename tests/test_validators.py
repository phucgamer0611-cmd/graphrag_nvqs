import json

import pytest

from backend.indexing.reports import (
    COMMUNITY_REPORT_RETRIES,
    REPORT_CACHE_VERSION,
    fit_community_context,
    generate_community_reports,
    report_context_budget,
    validate_community_report,
)
from data.src.tokens import count_tokens


def _report(findings):
    return {
        "title": "Product design",
        "summary": "The community discusses product development.",
        "rating": 6,
        "findings": findings,
    }


def test_community_report_accepts_one_to_five_findings():
    finding = {"summary": "Design", "explanation": "A supported point."}
    assert len(validate_community_report(_report([finding]))["findings"]) == 1
    assert len(validate_community_report(_report([finding] * 5))["findings"]) == 5
    with pytest.raises(ValueError, match="1 to 5"):
        validate_community_report(_report([]))
    with pytest.raises(ValueError, match="1 to 5"):
        validate_community_report(_report([finding] * 6))


def test_community_context_prioritizes_child_reports_within_budget():
    context, tokens = fit_community_context(
        [{"entity_id": "x", "name": "X", "type": "concept", "description": "d" * 100}],
        [],
        [
            {"title": "Low", "summary": "l" * 30, "importance": 1},
            {"title": "High", "summary": "h" * 30, "importance": 9},
        ],
        ctx_tokens=50,
        chars_per_token=2,
    )
    assert len(context) <= 100
    assert tokens <= 50
    assert "High" in context
    assert "Low" not in context


def test_community_context_is_trimmed_to_actual_token_budget():
    context, tokens = fit_community_context(
        [{"entity_id": "x", "name": "Design", "type": "concept", "description": "trade-offs " * 100}],
        [],
        [],
        ctx_tokens=50,
        chars_per_token=10000,
    )
    assert tokens == count_tokens(context)
    assert tokens <= 50
    assert report_context_budget(8192) == 6912
    with pytest.raises(ValueError, match="too small"):
        report_context_budget(1000)


class ReportClient:
    def __init__(self):
        self.queries = []
        self.writes = []

    def read_only_query(self, query, params=None):
        self.queries.append(query)
        if "RETURN community.community_id AS community_id" in query:
            return [
                {
                    "community_id": "c0-example",
                    "level": 0,
                    "paper_level": 0,
                    "title": "",
                    "summary": "",
                    "low_quality": False,
                    "report_llm_calls": 0,
                }
            ]
        if "entity.entity_id AS entity_id" in query:
            return [
                {
                    "entity_id": "design",
                    "name": "Design",
                    "type": "concept",
                    "description": "Product design.",
                }
            ]
        return []

    def write_query(self, query, params=None):
        self.writes.append((query, params))
        return []


class ReportModel:
    model = "qwen2.5:3b"

    def __init__(self):
        self.calls = 0
        self.messages = []

    def chat(self, messages, **kwargs):
        self.calls += 1
        self.messages.append(messages)
        return json.dumps(_report([]))


def test_invalid_report_is_retried_twice_then_saved_low_quality_and_cached(tmp_path):
    client = ReportClient()
    model = ReportModel()
    result = generate_community_reports(
        client,
        model,
        ctx_tokens=8192,
        cache_dir=tmp_path,
    )
    assert model.calls == COMMUNITY_REPORT_RETRIES + 1
    assert result["low_quality_report_count"] == 1
    assert client.writes[0][1]["low_quality"] is True
    assert client.writes[0][1]["findings_json"] == "[]"
    assert "Repair the response" in model.messages[1][0]["content"]
    assert result["report_tokens_by_level"]["0"] > 0

    resumed_model = ReportModel()
    resumed = generate_community_reports(
        ReportClient(),
        resumed_model,
        ctx_tokens=8192,
        cache_dir=tmp_path,
    )
    assert resumed_model.calls == 0
    assert resumed["low_quality_report_count"] == 1


def test_stored_report_from_an_older_cache_version_is_regenerated(tmp_path):
    class OldReportClient(ReportClient):
        def read_only_query(self, query, params=None):
            if "RETURN community.community_id AS community_id" in query:
                return [
                    {
                        "community_id": "c0-example",
                        "level": 0,
                        "paper_level": 0,
                        "title": "Old title",
                        "summary": "Old summary",
                        "low_quality": False,
                        "report_llm_calls": 1,
                        "report_cache_version": "podcast-community-report-v1",
                    }
                ]
            return super().read_only_query(query, params)

    class ValidReportModel(ReportModel):
        def chat(self, messages, **kwargs):
            self.calls += 1
            return json.dumps(_report([{"summary": "Design", "explanation": "A supported point."}]))

    client = OldReportClient()
    model = ValidReportModel()
    generate_community_reports(client, model, ctx_tokens=8192, cache_dir=tmp_path)

    assert model.calls == 1
    assert client.writes[0][1]["report_cache_version"] == REPORT_CACHE_VERSION
