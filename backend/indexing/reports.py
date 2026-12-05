"""Tóm tắt cộng đồng theo tầng với giới hạn ngữ cảnh."""

import json
import math
from typing import Any

import config
from backend.graph.neo4j_client import Neo4jClient
from backend.llm.prompts import community_report_messages


def _estimated_tokens(text: str, chars_per_token: float) -> int:
    return math.ceil(len(text) / chars_per_token)


def fit_community_context(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    child_reports: list[dict[str, Any]],
    ctx_tokens: int,
    chars_per_token: float = config.CHARS_PER_TOKEN,
) -> tuple[str, int]:
    if ctx_tokens < 1 or chars_per_token <= 0:
        raise ValueError("Ngân sách token và hệ số ký tự trên token phải lớn hơn 0.")
    budget = ctx_tokens * chars_per_token

    def render(entity_rows: list[dict[str, Any]], relation_rows: list[dict[str, Any]]) -> str:
        lines = ["Thực thể:"]
        lines.extend(
            f"- {item.get('name', '')} ({item.get('type', '')}): {item.get('description', '')}"
            for item in entity_rows
        )
        lines.append("Quan hệ:")
        lines.extend(
            f"- {item.get('source', '')} -> {item.get('target', '')} "
            f"({item.get('weight', 1)}): {item.get('description', '')}"
            for item in relation_rows
        )
        return "\n".join(lines)

    context = render(entities, relationships)
    if len(context) > budget and child_reports:
        context = "Báo cáo cộng đồng con:\n" + "\n".join(
            f"- {item.get('title', '')}: {item.get('summary', '')}" for item in child_reports
        )
    if len(context) > budget:
        degree: dict[str, int] = {}
        for relationship in relationships:
            for key in (relationship.get("source_key"), relationship.get("target_key")):
                if key:
                    degree[key] = degree.get(key, 0) + 1
        ordered = sorted(
            entities,
            key=lambda item: (-degree.get(item.get("key", ""), 0), item.get("key", "")),
        )
        selected: list[dict[str, Any]] = []
        for entity in ordered:
            candidate = render(selected + [entity], [])
            if len(candidate) > budget:
                continue
            selected.append(entity)
        selected_keys = {item.get("key") for item in selected}
        selected_relationships = [
            item
            for item in relationships
            if item.get("source_key") in selected_keys and item.get("target_key") in selected_keys
        ]
        context = render(selected, selected_relationships)
    if len(context) > budget:
        context = context[: max(1, int(budget))]
    return context, _estimated_tokens(context, chars_per_token)


def validate_community_report(value: dict[str, Any]) -> dict[str, Any]:
    title = str(value.get("title", "")).strip()
    summary = str(value.get("summary", "")).strip()
    findings = value.get("findings")
    if not title or not summary:
        raise ValueError("Báo cáo cộng đồng cần title và summary.")
    if not isinstance(findings, list) or not 3 <= len(findings) <= 5:
        raise ValueError("Báo cáo cộng đồng cần từ 3 đến 5 finding.")
    try:
        rating = float(value.get("rating"))
    except (TypeError, ValueError) as error:
        raise ValueError("rating phải là số từ 0 đến 10.") from error
    if not 0 <= rating <= 10:
        raise ValueError("rating phải nằm trong khoảng 0 đến 10.")
    normalized_findings = []
    for finding in findings:
        if not isinstance(finding, dict):
            raise ValueError("Mỗi finding phải là một object.")
        finding_summary = str(finding.get("summary", "")).strip()
        explanation = str(finding.get("explanation", "")).strip()
        if not finding_summary or not explanation:
            raise ValueError("Mỗi finding cần summary và explanation.")
        normalized_findings.append({"summary": finding_summary, "explanation": explanation})
    return {
        "title": title,
        "summary": summary,
        "rating": rating,
        "findings": normalized_findings,
    }


def generate_community_reports(
    client: Neo4jClient,
    llm: Any,
    *,
    ctx_tokens: int = config.CTX_TOKENS,
    chars_per_token: float = config.CHARS_PER_TOKEN,
) -> dict[str, Any]:
    communities = client.read_only_query(
        "MATCH (community:Community) RETURN community.community_id AS community_id, "
        "community.level AS level, community.title AS title, community.summary AS summary "
        "ORDER BY community.level DESC, community.community_id"
    )
    reports = []
    for position, community in enumerate(communities, start=1):
        community_id = community["community_id"]
        if community.get("summary") and community.get("title"):
            reports.append(
                {
                    "community_id": community_id,
                    "level": community["level"],
                    "tokens": _estimated_tokens(str(community["summary"]), chars_per_token),
                }
            )
            continue
        print(f"Đang tóm tắt cộng đồng {position}/{len(communities)}: {community_id}")
        entities = client.read_only_query(
            "MATCH (entity:Entity)-[:IN_COMMUNITY]->(:Community {community_id: $community_id}) "
            "RETURN entity.key AS key, entity.name AS name, entity.type AS type, "
            "entity.description AS description ORDER BY entity.key",
            {"community_id": community_id},
        )
        entity_keys = [item["key"] for item in entities]
        relationships = (
            client.read_only_query(
                "MATCH (source:Entity)-[relationship:RELATED]->(target:Entity) "
                "WHERE source.key IN $keys AND target.key IN $keys "
                "RETURN source.key AS source_key, source.name AS source, target.key AS target_key, "
                "target.name AS target, relationship.description AS description, "
                "relationship.weight AS weight ORDER BY source.key, target.key",
                {"keys": entity_keys},
            )
            if entity_keys
            else []
        )
        children = client.read_only_query(
            "MATCH (child:Community)-[:CHILD_OF]->(:Community {community_id: $community_id}) "
            "RETURN child.title AS title, child.summary AS summary ORDER BY child.community_id",
            {"community_id": community_id},
        )
        context, _ = fit_community_context(
            entities,
            relationships,
            children,
            ctx_tokens=ctx_tokens,
            chars_per_token=chars_per_token,
        )
        raw = llm.chat(
            community_report_messages(context),
            json_mode=True,
            temperature=0.1,
            num_predict=1536,
        )
        from backend.indexing.extract import parse_json_object

        report = validate_community_report(parse_json_object(raw))
        findings_json = json.dumps(report["findings"], ensure_ascii=False)
        client.write_query(
            "MATCH (community:Community {community_id: $community_id}) "
            "SET community.title = $title, community.summary = $summary, "
            "community.rating = $rating, community.findings_json = $findings_json",
            {
                "community_id": community_id,
                "title": report["title"],
                "summary": report["summary"],
                "rating": report["rating"],
                "findings_json": findings_json,
            },
        )
        reports.append(
            {
                "community_id": community_id,
                "level": community["level"],
                "tokens": _estimated_tokens(report["summary"] + findings_json, chars_per_token),
            }
        )
    return {
        "report_count": len(reports),
        "report_tokens_by_level": {
            str(level): sum(item["tokens"] for item in reports if item["level"] == level)
            for level in sorted({item["level"] for item in reports})
        },
    }
