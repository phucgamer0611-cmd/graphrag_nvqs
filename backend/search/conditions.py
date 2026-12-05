"""Podcast retrieval conditions with a shared context budget."""

import random
import time
from typing import Any

from backend.indexing.communities import communities_at_level
from backend.indexing.extract import parse_json_object
from backend.llm.prompts import (
    final_answer_messages,
    map_summary_messages,
    normal_answer_messages,
)
from backend.service import Answer, ContextItem
from data.src.tokens import count_tokens

MAP_REPAIR_RETRIES = 2


def _report_text(report: dict[str, Any]) -> str:
    findings = report.get("findings_json") or "[]"
    return (
        f"Title: {report.get('title', '')}\n"
        f"Summary: {report.get('summary', '')}\n"
        f"Findings: {findings}"
    )


def _pack_reports(reports: list[dict[str, Any]], budget: int) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_tokens = 0
    for report in reports:
        tokens = count_tokens(_report_text(report))
        if current and current_tokens + tokens > budget:
            groups.append(current)
            current = []
            current_tokens = 0
        if tokens > budget:
            report = dict(report)
            report["summary"] = str(report.get("summary", ""))[: budget * 3]
            report["findings_json"] = "[]"
            tokens = count_tokens(_report_text(report))
        current.append(report)
        current_tokens += tokens
    if current:
        groups.append(current)
    return groups


def _validate_map_items(value: dict[str, Any]) -> list[dict[str, Any]]:
    items = value.get("items")
    if not isinstance(items, list):
        raise ValueError("Map response must contain an items array.")
    valid = []
    invalid_count = 0
    for item in items:
        if not isinstance(item, dict):
            invalid_count += 1
            continue
        summary = str(item.get("summary", "")).strip()
        explanation = str(item.get("explanation", "")).strip()
        try:
            usefulness = float(item.get("usefulness"))
        except (TypeError, ValueError):
            invalid_count += 1
            continue
        if not summary or not explanation or not 0 <= usefulness <= 100:
            invalid_count += 1
            continue
        valid.append(
            {
                "summary": summary,
                "explanation": explanation,
                "usefulness": usefulness,
            }
        )
    if invalid_count:
        raise ValueError(f"Map response contains {invalid_count} invalid items.")
    return valid


def _map_batch(
    question: str,
    reports: list[dict[str, Any]],
    llm: Any,
) -> tuple[list[dict[str, Any]], int]:
    context = "\n\n".join(_report_text(report) for report in reports)
    messages = map_summary_messages(question, context)
    candidate: dict[str, Any] = {}
    items: list[dict[str, Any]] = []
    last_error: str | None = None
    for attempt in range(MAP_REPAIR_RETRIES + 1):
        raw = llm.chat(
            messages,
            json_mode=True,
            temperature=0.2,
            num_predict=2048,
        )
        try:
            candidate = parse_json_object(raw)
            items = _validate_map_items(candidate)
            return items, 0
        except ValueError as error:
            last_error = str(error)
            if attempt < MAP_REPAIR_RETRIES:
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "Repair the response as exactly one JSON object with an items array. "
                            "Each item needs non-empty summary and explanation and a numeric "
                            "usefulness score from 0 to 100. Output JSON only."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {question}\n\nContext:\n{context}\n\n"
                            f"Validation issue: {last_error}\n\nResponse to repair:\n{raw}"
                        ),
                    },
                ]
    partial = candidate.get("items", [])
    if isinstance(partial, list):
        for item in partial:
            if not isinstance(item, dict):
                continue
            try:
                score = float(item.get("usefulness"))
            except (TypeError, ValueError):
                continue
            summary = str(item.get("summary", "")).strip()
            explanation = str(item.get("explanation", "")).strip()
            if summary and explanation and 0 <= score <= 100:
                items.append(
                    {
                        "summary": summary,
                        "explanation": explanation,
                        "usefulness": score,
                    }
                )
    print(f"Map output retained {len(items)} valid items with low_quality=true: {last_error}")
    return items, 1


def _answer_from_context(
    condition: str,
    question: str,
    context: str,
    context_items: list[ContextItem],
    llm: Any,
    *,
    map_calls: int = 0,
) -> Answer:
    started = time.perf_counter()
    before = llm.calls
    answer_text = llm.chat(
        final_answer_messages(question, context),
        temperature=0.2,
        num_predict=2048,
    )
    return Answer(
        condition=condition,
        question=question,
        text=answer_text,
        ctx_tokens=count_tokens(context),
        llm_calls=map_calls + llm.calls - before,
        seconds=time.perf_counter() - started,
        context=context_items,
    )


def normal_answer(question: str, llm: Any) -> Answer:
    started = time.perf_counter()
    before = llm.calls
    answer_text = llm.chat(
        normal_answer_messages(question),
        temperature=0.2,
        num_predict=2048,
    )
    return Answer(
        condition="normal",
        question=question,
        text=answer_text,
        ctx_tokens=0,
        llm_calls=llm.calls - before,
        seconds=time.perf_counter() - started,
        context=[],
    )


def ss_answer(
    question: str,
    client: Any,
    embedder: Any,
    llm: Any,
    *,
    context_budget: int,
    top_k: int = 30,
) -> Answer:
    started = time.perf_counter()
    embedding_calls_before = int(getattr(embedder, "calls", 0))
    query_vector = embedder.embed([question])[0].tolist()
    rows = client.read_only_query(
        "CALL db.index.vector.queryNodes('chunk_embedding_index', $top_k, $embedding) "
        "YIELD node, score MATCH (node)-[:PART_OF]->(document:Document) "
        "RETURN node.chunk_id AS chunk_id, node.text AS text, "
        "document.title AS title, score ORDER BY score DESC",
        {"top_k": top_k, "embedding": query_vector},
    )
    items = []
    context_lines = []
    used_tokens = 0
    for row in rows:
        text = str(row.get("text") or "")
        tokens = count_tokens(text)
        if items and used_tokens + tokens > context_budget:
            continue
        if tokens > context_budget:
            text = text[: context_budget * 3]
            tokens = count_tokens(text)
        items.append(
            ContextItem(
                kind="chunk",
                ref_id=str(row["chunk_id"]),
                title=str(row.get("title") or ""),
                text=text,
                score=float(row["score"]),
            )
        )
        context_lines.append(text)
        used_tokens += tokens
    answer = _answer_from_context(
        "ss",
        question,
        "\n\n".join(context_lines),
        items,
        llm,
    )
    answer.llm_calls += int(getattr(embedder, "calls", 0)) - embedding_calls_before
    answer.seconds = time.perf_counter() - started
    return answer


def map_reduce_answer(
    condition: str,
    question: str,
    reports: list[dict[str, Any]],
    llm: Any,
    *,
    context_budget: int,
    seed: int,
) -> Answer:
    shuffled = list(reports)
    random.Random(seed).shuffle(shuffled)
    batches = _pack_reports(shuffled, context_budget)
    map_items: list[dict[str, Any]] = []
    map_calls_before = llm.calls
    for batch in batches:
        items, low_quality = _map_batch(question, batch, llm)
        if low_quality:
            print(f"Map batch for {condition} retained partial results with low_quality=true.")
        source_ids = [
            str(report.get("community_id") or report.get("chunk_id") or "")
            for report in batch
        ]
        for item in items:
            item["community_ids"] = source_ids
        map_items.extend(items)
    total_map_calls = llm.calls - map_calls_before

    ranked = sorted(
        map_items,
        key=lambda item: (-item["usefulness"], item["summary"].casefold()),
    )
    selected: list[dict[str, Any]] = []
    selected_items: list[ContextItem] = []
    context_tokens = 0
    for item in ranked:
        text = f"{item['summary']}\n{item['explanation']}"
        tokens = count_tokens(text)
        if context_tokens + tokens > context_budget:
            continue
        selected.append(item)
        selected_items.append(
            ContextItem(
                kind="community",
                ref_id=",".join(item.get("community_ids", [])) or "map-summary",
                title=item["summary"],
                text=item["explanation"],
                score=item["usefulness"],
            )
        )
        context_tokens += tokens
    context = "\n\n".join(
        f"{item['summary']}\n{item['explanation']}" for item in selected
    )
    answer = _answer_from_context(
        condition,
        question,
        context,
        selected_items,
        llm,
        map_calls=total_map_calls,
    )
    return answer


def community_answer(
    condition: str,
    question: str,
    client: Any,
    llm: Any,
    *,
    context_budget: int,
    seed: int,
) -> Answer:
    level = int(condition[1:])
    reports = communities_at_level(client, level)
    if not reports:
        raise ValueError(f"No community reports exist for paper level C{level}.")
    return map_reduce_answer(
        condition,
        question,
        reports,
        llm,
        context_budget=context_budget,
        seed=seed,
    )


def ts_answer(
    question: str,
    client: Any,
    llm: Any,
    *,
    context_budget: int,
    seed: int,
) -> Answer:
    rows = client.read_only_query(
        "MATCH (chunk:Chunk)-[:PART_OF]->(document:Document) "
        "RETURN chunk.chunk_id AS community_id, chunk.text AS summary, "
        "document.title AS title, '[]' AS findings_json "
        "ORDER BY chunk.chunk_id"
    )
    return map_reduce_answer(
        "ts",
        question,
        rows,
        llm,
        context_budget=context_budget,
        seed=seed,
    )
