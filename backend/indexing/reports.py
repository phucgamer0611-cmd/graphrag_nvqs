"""Summarize communities from fine to coarse under an 8k-token budget."""

import hashlib
import json
from pathlib import Path
from typing import Any

import config
from backend.graph.neo4j_client import Neo4jClient
from backend.llm.prompts import community_report_messages, community_report_repair_messages
from data.src.tokens import count_tokens

COMMUNITY_REPORT_RETRIES = 2
REPORT_OUTPUT_TOKENS = 1024
REPORT_PROMPT_RESERVE = 256
REPORT_CACHE_VERSION = "podcast-community-report-v3-numctx8192-output1024"


def _report_cache_key(model: str, context: str, ctx_tokens: int) -> str:
    payload = "\0".join((REPORT_CACHE_VERSION, model, str(ctx_tokens), context))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def report_context_budget(model_context_tokens: int = config.CTX_TOKENS) -> int:
    budget = model_context_tokens - REPORT_OUTPUT_TOKENS - REPORT_PROMPT_RESERVE
    if budget < 1:
        raise ValueError("Model context is too small for community report generation.")
    return budget


def fit_community_context(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    child_reports: list[dict[str, Any]],
    ctx_tokens: int,
    chars_per_token: float = config.CHARS_PER_TOKEN,
) -> tuple[str, int]:
    if ctx_tokens < 1 or chars_per_token <= 0:
        raise ValueError("Token budget and characters-per-token must be positive.")
    budget = ctx_tokens * chars_per_token

    def render(entity_rows: list[dict[str, Any]], relation_rows: list[dict[str, Any]]) -> str:
        lines = ["Entities:"]
        lines.extend(
            f"- {item.get('name', '')} ({item.get('type', '')}): {item.get('description', '')}"
            for item in entity_rows
        )
        lines.append("Relationships:")
        lines.extend(
            f"- {item.get('source', '')} -> {item.get('target', '')} "
            f"({item.get('weight', 1)}): {item.get('description', '')}"
            for item in relation_rows
        )
        return "\n".join(lines)

    context = render(entities, relationships)
    used_child_reports = False
    if len(context) > budget and child_reports:
        prioritized_children = sorted(
            child_reports,
            key=lambda item: (-float(item.get("importance", 0)), item.get("title", "")),
        )
        lines = ["Child community reports:"]
        for item in prioritized_children:
            line = f"- {item.get('title', '')}: {item.get('summary', '')}"
            candidate = "\n".join(lines + [line])
            if len(candidate) <= budget:
                lines.append(line)
                continue
            if len(lines) == 1:
                available = max(0, budget - len("\n".join(lines)) - 1)
                if available:
                    lines.append(line[:available])
            break
        context = "\n".join(lines)
        used_child_reports = True
    if len(context) > budget and not used_child_reports:
        degree: dict[str, int] = {}
        for relationship in relationships:
            for key in (relationship.get("source_id"), relationship.get("target_id")):
                if key:
                    degree[key] = degree.get(key, 0) + 1
        ordered = sorted(
            entities,
            key=lambda item: (
                -degree.get(item.get("entity_id", ""), 0),
                item.get("entity_id", ""),
            ),
        )
        selected: list[dict[str, Any]] = []
        for entity in ordered:
            candidate = render(selected + [entity], [])
            if len(candidate) > budget:
                continue
            selected.append(entity)
        selected_keys = {item.get("entity_id") for item in selected}
        selected_relationships = [
            item
            for item in relationships
            if item.get("source_id") in selected_keys
            and item.get("target_id") in selected_keys
        ]
        context = render(selected, selected_relationships)
    if len(context) > budget:
        context = context[: max(1, int(budget))]
    while context and count_tokens(context) > ctx_tokens:
        context = context[: max(1, int(len(context) * 0.9))]
    return context, count_tokens(context)


def validate_community_report(value: dict[str, Any]) -> dict[str, Any]:
    title = str(value.get("title", "")).strip()
    summary = str(value.get("summary", "")).strip()
    findings = value.get("findings")
    if not title or not summary:
        raise ValueError("Community reports need title and summary.")
    if not isinstance(findings, list) or not 1 <= len(findings) <= 5:
        raise ValueError("Community reports need 1 to 5 findings.")
    try:
        rating = float(value.get("rating"))
    except (TypeError, ValueError) as error:
        raise ValueError("rating must be a number from 0 to 10.") from error
    if not 0 <= rating <= 10:
        raise ValueError("rating must be from 0 to 10.")
    normalized_findings = []
    for finding in findings:
        if not isinstance(finding, dict):
            raise ValueError("Each finding must be an object.")
        finding_summary = str(finding.get("summary", "")).strip()
        explanation = str(finding.get("explanation", "")).strip()
        if not finding_summary or not explanation:
            raise ValueError("Each finding needs summary and explanation.")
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
    title = str(value.get("title", "")).strip() or f"Community {community_id}"
    summary = str(value.get("summary", "")).strip() or (
        "A valid report could not be generated after two format-repair attempts."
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
        summary += f" Context: {context[:500]}"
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
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    communities = client.read_only_query(
        "MATCH (community:Community) RETURN community.community_id AS community_id, "
        "community.level AS level, community.paper_level AS paper_level, "
        "community.title AS title, community.summary AS summary, "
        "community.findings_json AS findings_json, "
        "community.low_quality AS low_quality, "
        "community.report_llm_calls AS report_llm_calls, "
        "community.report_cache_version AS report_cache_version "
        "ORDER BY community.paper_level DESC, community.community_id"
    )
    has_multiple_levels = len({community["level"] for community in communities}) >= 2
    reports = []
    low_quality_count = 0
    llm_calls_total = 0
    report_cache_dir = cache_dir or config.GRAPH_CACHE_DIR / "community_reports"
    report_cache_dir.mkdir(parents=True, exist_ok=True)

    def log_progress(position: int) -> None:
        if position % 10 == 0 or position == len(communities):
            remaining = len(communities) - position
            print(
                f"Report progress {position}/{len(communities)}: "
                f"{llm_calls_total} LLM calls completed; estimated "
                f"{remaining}-{remaining * (COMMUNITY_REPORT_RETRIES + 1)} calls remaining."
            )

    for position, community in enumerate(communities, start=1):
        community_id = community["community_id"]
        if (
            community.get("summary")
            and community.get("title")
            and community.get("report_cache_version") == REPORT_CACHE_VERSION
        ):
            low_quality = bool(community.get("low_quality", False))
            low_quality_count += int(low_quality)
            llm_calls_total += int(community.get("report_llm_calls") or 0)
            reports.append(
                {
                    "community_id": community_id,
                    "level": community["level"],
                    "paper_level": community["paper_level"],
                    "tokens": count_tokens(
                        str(community.get("title") or "")
                        + " "
                        + str(community["summary"])
                        + " "
                        + str(community.get("findings_json") or "")
                    ),
                    "low_quality": low_quality,
                }
            )
            log_progress(position)
            continue
        print(f"Summarizing community {position}/{len(communities)}: {community_id}")
        entities = client.read_only_query(
            "MATCH (entity:Entity)-[:IN_COMMUNITY]->(:Community {community_id: $community_id}) "
            "RETURN entity.entity_id AS entity_id, entity.name AS name, entity.type AS type, "
            "entity.description AS description ORDER BY entity.entity_id",
            {"community_id": community_id},
        )
        entity_ids = [item["entity_id"] for item in entities]
        relationships = (
            client.read_only_query(
                "MATCH (source:Entity)-[relationship:RELATED]->(target:Entity) "
                "WHERE source.entity_id IN $entity_ids AND target.entity_id IN $entity_ids "
                "RETURN source.entity_id AS source_id, source.name AS source, "
                "target.entity_id AS target_id, "
                "target.name AS target, relationship.description AS description, "
                "relationship.weight AS weight ORDER BY source.entity_id, target.entity_id",
                {"entity_ids": entity_ids},
            )
            if entity_ids
            else []
        )
        children = (
            client.read_only_query(
                "MATCH (child:Community)-[:CHILD_OF]->(:Community {community_id: $community_id}) "
                "RETURN child.title AS title, child.summary AS summary, "
                "toFloat(child.n_entities) AS importance "
                "ORDER BY importance DESC, child.community_id",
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

        cache_key = _report_cache_key(llm.model, context, ctx_tokens)
        cache_path = report_cache_dir / f"{cache_key}.json"
        report: dict[str, Any] | None = None
        report_llm_calls = 0
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("cache_version") != REPORT_CACHE_VERSION:
                raise ValueError(f"Unsupported report cache version: {cache_path}")
            report = (
                _low_quality_report(cached, community_id, context)
                if cached.get("low_quality")
                else validate_community_report(cached)
            )
            report_llm_calls = int(cached.get("llm_calls", 0))
            print(f"Reused cached community report for {community_id}.")
        else:
            messages = community_report_messages(context)
            candidate: dict[str, Any] = {}
            last_error: ValueError | None = None
            report_calls_before = llm.calls
            for attempt in range(COMMUNITY_REPORT_RETRIES + 1):
                raw = llm.chat(
                    messages,
                    json_mode=True,
                    temperature=0.1,
                    num_predict=REPORT_OUTPUT_TOKENS,
                )
                try:
                    candidate = parse_json_object(raw)
                    report = validate_community_report(candidate)
                    break
                except ValueError as error:
                    last_error = error
                    if attempt < COMMUNITY_REPORT_RETRIES:
                        messages = community_report_repair_messages(
                            context,
                            raw,
                            str(error),
                        )
                    else:
                        report = _low_quality_report(candidate, community_id, context)
                        print(
                            f"Community {community_id}: invalid after "
                            f"{COMMUNITY_REPORT_RETRIES} format repairs; "
                            f"saving low_quality=true ({last_error})."
                        )
            if report is None:
                raise RuntimeError(f"Could not create a report for community {community_id}.")
            report_llm_calls = llm.calls - report_calls_before
            cached_report = {
                **report,
                "llm_calls": report_llm_calls,
                "cache_version": REPORT_CACHE_VERSION,
            }
            temporary_path = cache_path.with_suffix(".json.tmp")
            temporary_path.write_text(
                json.dumps(cached_report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(cache_path)
        llm_calls_total += report_llm_calls
        findings_json = json.dumps(report["findings"], ensure_ascii=False)
        client.write_query(
            "MATCH (community:Community {community_id: $community_id}) "
            "SET community.title = $title, community.summary = $summary, "
            "community.rating = $rating, community.findings_json = $findings_json, "
            "community.low_quality = $low_quality, "
            "community.report_llm_calls = $report_llm_calls, "
            "community.report_cache_version = $report_cache_version",
            {
                "community_id": community_id,
                "title": report["title"],
                "summary": report["summary"],
                "rating": report["rating"],
                "findings_json": findings_json,
                "low_quality": report["low_quality"],
                "report_llm_calls": report_llm_calls,
                "report_cache_version": REPORT_CACHE_VERSION,
            },
        )
        low_quality_count += int(report["low_quality"])
        reports.append(
            {
                "community_id": community_id,
                "level": community["level"],
                "paper_level": community["paper_level"],
                "tokens": count_tokens(
                    report["title"] + " " + report["summary"] + " " + findings_json
                ),
                "low_quality": report["low_quality"],
            }
        )
        log_progress(position)
    return {
        "report_count": len(reports),
        "low_quality_report_count": low_quality_count,
        "llm_calls": llm_calls_total,
        "report_tokens_by_level": {
            str(level): sum(
                item["tokens"] for item in reports if item["paper_level"] == level
            )
            for level in sorted({item["paper_level"] for item in reports})
        },
    }
