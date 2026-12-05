"""Tóm tắt cộng đồng theo tầng với giới hạn ngữ cảnh."""

import json
import math
from typing import Any

import config
from backend.graph.neo4j_client import Neo4jClient
from backend.llm.prompts import community_report_messages, community_report_repair_messages

COMMUNITY_REPORT_RETRIES = 2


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
    if not isinstance(findings, list) or not 1 <= len(findings) <= 5:
        raise ValueError("Báo cáo cộng đồng cần từ 1 đến 5 finding.")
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
        "low_quality": False,
    }


def _low_quality_report(
    value: dict[str, Any],
    community_id: str,
    context: str,
) -> dict[str, Any]:
    title = str(value.get("title", "")).strip() or f"Cộng đồng {community_id}"
    summary = str(value.get("summary", "")).strip() or (
        "Không tạo được báo cáo hợp lệ sau hai lần thử sửa định dạng."
    )
    try:
        rating = float(value.get("rating"))
    except (TypeError, ValueError):
        rating = 0.0
    if not 0 <= rating <= 10:
        rating = 0.0

    raw_findings = value.get("findings")
    findings = []
    if isinstance(raw_findings, list):
        for finding in raw_findings:
            if not isinstance(finding, dict):
                continue
            finding_summary = str(finding.get("summary", "")).strip()
            explanation = str(finding.get("explanation", "")).strip()
            if finding_summary and explanation:
                findings.append({"summary": finding_summary, "explanation": explanation})
            if len(findings) == 5:
                break

    if not str(value.get("summary", "")).strip() and context:
        summary += f" Ngữ cảnh: {context[:500]}"
    return {
        "title": title,
        "summary": summary,
        "rating": rating,
        "findings": findings,
        "low_quality": True,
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
        "community.level AS level, community.title AS title, community.summary AS summary, "
        "community.low_quality AS low_quality, "
        "community.report_llm_calls AS report_llm_calls "
        "ORDER BY community.level DESC, community.community_id"
    )
    has_multiple_levels = len({community["level"] for community in communities}) >= 2
    reports = []
    low_quality_count = 0
    llm_calls_total = 0

    def log_progress(position: int) -> None:
        if position % 10 == 0 or position == len(communities):
            remaining = len(communities) - position
            print(
                f"Tiến độ báo cáo {position}/{len(communities)}: LLM đã chạy "
                f"{llm_calls_total}; ước tính còn {remaining}-"
                f"{remaining * (COMMUNITY_REPORT_RETRIES + 1)} lượt."
            )

    for position, community in enumerate(communities, start=1):
        community_id = community["community_id"]
        if community.get("summary") and community.get("title"):
            low_quality = bool(community.get("low_quality", False))
            low_quality_count += int(low_quality)
            llm_calls_total += int(community.get("report_llm_calls") or 0)
            reports.append(
                {
                    "community_id": community_id,
                    "level": community["level"],
                    "tokens": _estimated_tokens(str(community["summary"]), chars_per_token),
                    "low_quality": low_quality,
                }
            )
            log_progress(position)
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
        children = (
            client.read_only_query(
                "MATCH (child:Community)-[:CHILD_OF]->(:Community {community_id: $community_id}) "
                "RETURN child.title AS title, child.summary AS summary ORDER BY child.community_id",
                {"community_id": community_id},
            )
            if has_multiple_levels
            else []
        )
        context, _ = fit_community_context(
            entities,
            relationships,
            children,
            ctx_tokens=ctx_tokens,
            chars_per_token=chars_per_token,
        )
        from backend.indexing.extract import parse_json_object

        messages = community_report_messages(context)
        candidate: dict[str, Any] = {}
        report: dict[str, Any] | None = None
        last_error: ValueError | None = None
        report_calls_before = llm.calls
        for attempt in range(COMMUNITY_REPORT_RETRIES + 1):
            raw = llm.chat(
                messages,
                json_mode=True,
                temperature=0.1,
                num_predict=1536,
            )
            try:
                candidate = parse_json_object(raw)
                report = validate_community_report(candidate)
                break
            except ValueError as error:
                last_error = error
                if attempt < COMMUNITY_REPORT_RETRIES:
                    messages = community_report_repair_messages(context, raw, str(error))
                else:
                    report = _low_quality_report(candidate, community_id, context)
                    print(
                        f"Cộng đồng {community_id}: vẫn không đủ định dạng sau "
                        f"{COMMUNITY_REPORT_RETRIES} lần sửa; "
                        f"lưu báo cáo low_quality=true ({last_error})."
                    )
        if report is None:
            raise RuntimeError(f"Không tạo được báo cáo cho cộng đồng {community_id}.")

        report_llm_calls = llm.calls - report_calls_before
        llm_calls_total += report_llm_calls
        findings_json = json.dumps(report["findings"], ensure_ascii=False)
        client.write_query(
            "MATCH (community:Community {community_id: $community_id}) "
            "SET community.title = $title, community.summary = $summary, "
            "community.rating = $rating, community.findings_json = $findings_json, "
            "community.low_quality = $low_quality, "
            "community.report_llm_calls = $report_llm_calls",
            {
                "community_id": community_id,
                "title": report["title"],
                "summary": report["summary"],
                "rating": report["rating"],
                "findings_json": findings_json,
                "low_quality": report["low_quality"],
                "report_llm_calls": report_llm_calls,
            },
        )
        low_quality_count += int(report["low_quality"])
        reports.append(
            {
                "community_id": community_id,
                "level": community["level"],
                "tokens": _estimated_tokens(report["summary"] + findings_json, chars_per_token),
                "low_quality": report["low_quality"],
            }
        )
        log_progress(position)
    return {
        "report_count": len(reports),
        "low_quality_report_count": low_quality_count,
        "llm_calls": llm_calls_total,
        "report_tokens_by_level": {
            str(level): sum(item["tokens"] for item in reports if item["level"] == level)
            for level in sorted({item["level"] for item in reports})
        },
    }
