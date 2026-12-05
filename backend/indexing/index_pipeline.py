"""Resumable GraphRAG indexing for the paper600 podcast chunks."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import config
from backend.graph.neo4j_client import Neo4jClient
from backend.indexing.build_graph import merge_extractions, write_graph
from backend.indexing.communities import build_communities
from backend.indexing.extract import (
    EXTRACTION_REPAIR_RETRIES,
    _cache_key,
    extract_chunk,
)
from backend.indexing.reports import (
    COMMUNITY_REPORT_RETRIES,
    generate_community_reports,
    report_context_budget,
)
from backend.llm.ollama_client import OllamaClient
from data.src.embeddings import OllamaEmbedder
from data.src.tokens import count_tokens

STEPS = ("chunks", "extract", "graph", "communities", "reports")
ESTIMATED_ENTITIES_PER_UNCACHED_CHUNK = 8


def load_chunks(chunk_mode: str = config.GRAPH_CHUNKS) -> list[dict[str, Any]]:
    if chunk_mode != "paper600":
        raise ValueError("Graph indexing and SS retrieval require GRAPH_CHUNKS=paper600.")
    path = config.PROCESSED_DIR / "chunks_paper600.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Paper600 input chunks do not exist: {path}")
    chunks = _read_jsonl(path)
    if not chunks:
        raise ValueError(f"Paper600 input file is empty: {path}")
    required = {"chunk_id", "doc_id", "index", "text"}
    for row in chunks:
        missing = required - row.keys()
        if missing:
            raise ValueError(
                f"Chunk {row.get('chunk_id', '<unknown>')} lacks fields: {sorted(missing)}"
            )
    return chunks


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at {path}, line {line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}, line {line_number}.")
            rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def _load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"steps": {}}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid graph index state file: {error}") from error
    if not isinstance(state, dict) or not isinstance(state.get("steps", {}), dict):
        raise ValueError("graph_index_state.json has an invalid structure.")
    state.setdefault("steps", {})
    return state


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def _source_fingerprint(chunks: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(str(chunk["chunk_id"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(chunk["text"]).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _resume_step(state: dict[str, Any], fingerprint: str) -> str | None:
    if state.get("source_fingerprint") != fingerprint:
        return "chunks"
    steps = state.get("steps", {})
    for step in STEPS:
        if not steps.get(step, {}).get("done"):
            return step
    return None


def _embedding_rows(
    chunks: list[dict[str, Any]],
    embeddings: Any,
    titles_by_doc: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(embeddings) != len(chunks):
        raise RuntimeError("Embedding count does not match the number of input chunks.")
    documents: dict[str, dict[str, str]] = {}
    rows = []
    for chunk, embedding in zip(chunks, embeddings):
        vector = [float(value) for value in embedding]
        if len(vector) != config.EMBED_DIM:
            raise RuntimeError(
                f"Expected {config.EMBED_DIM} embedding dimensions, received {len(vector)}."
            )
        doc_id = str(chunk["doc_id"])
        title = str(chunk.get("title") or titles_by_doc.get(doc_id) or doc_id)
        documents[doc_id] = {"doc_id": doc_id, "title": title}
        rows.append(
            {
                "chunk_id": str(chunk["chunk_id"]),
                "doc_id": doc_id,
                "index": int(chunk["index"]),
                "text": str(chunk["text"]),
                "n_tokens": int(chunk.get("n_tokens") or count_tokens(str(chunk["text"]))),
                "char_start": int(chunk.get("char_start", 0)),
                "char_end": int(chunk.get("char_end", len(str(chunk["text"])))),
                "embedding": vector,
            }
        )
    return list(documents.values()), rows


def _embed_and_write_chunks(
    client: Neo4jClient,
    embedder: OllamaEmbedder,
    chunks: list[dict[str, Any]],
) -> int:
    documents_path = config.PROCESSED_DIR / "documents.jsonl"
    titles_by_doc = {
        row["doc_id"]: row.get("title", row["doc_id"])
        for row in _read_jsonl(documents_path)
    }
    vectors = embedder.embed([str(chunk["text"]) for chunk in chunks])
    if len(vectors) != len(chunks):
        raise RuntimeError("Ollama returned an unexpected embedding matrix shape.")
    documents, rows = _embedding_rows(chunks, vectors, titles_by_doc)
    client.write_batch(
        "UNWIND $rows AS row MERGE (document:Document {doc_id: row.doc_id}) "
        "SET document.title = row.title",
        documents,
    )
    written = client.write_batch(
        "UNWIND $rows AS row MERGE (chunk:Chunk {chunk_id: row.chunk_id}) "
        "SET chunk.doc_id = row.doc_id, chunk.index = row.index, chunk.text = row.text, "
        "chunk.n_tokens = row.n_tokens, chunk.char_start = row.char_start, "
        "chunk.char_end = row.char_end, chunk.embedding = row.embedding "
        "WITH row, chunk MATCH (document:Document {doc_id: row.doc_id}) "
        "MERGE (chunk)-[:PART_OF]->(document)",
        rows,
        batch_size=32,
    )
    return written


def _extract_all(
    chunks: list[dict[str, Any]],
    llm: OllamaClient,
    cache_dir: Path,
    output_path: Path,
    max_gleaning: int,
) -> tuple[dict[str, dict[str, Any]], int, int, int]:
    existing = {row["chunk_id"]: row for row in _read_jsonl(output_path)}
    chunk_ids = {str(chunk["chunk_id"]) for chunk in chunks}
    updated = {key: value for key, value in existing.items() if key in chunk_ids}
    calls_done = sum(int(row.get("llm_calls", 0)) for row in updated.values())
    low_quality_count = sum(bool(row.get("low_quality")) for row in updated.values())
    skipped_relationship_count = sum(
        int(row.get("skipped_relationship_count", 0)) for row in updated.values()
    )

    for position, chunk in enumerate(chunks, start=1):
        chunk_id = str(chunk["chunk_id"])
        cache_key = _cache_key(chunk, llm.model, "English", max_gleaning)
        previous = updated.get(chunk_id)
        if previous and previous.get("cache_key") == cache_key:
            print(f"Chunk {position}/{len(chunks)}: reused cached extraction for {chunk_id}.")
        else:
            print(f"Extracting chunk {position}/{len(chunks)}: {chunk_id}.")
            calls_before = llm.calls
            extracted = extract_chunk(
                chunk,
                llm,
                max_gleaning=max_gleaning,
                cache_dir=cache_dir,
                language="English",
            )
            call_count = llm.calls - calls_before
            row = {
                "chunk_id": chunk_id,
                **extracted,
                "llm_calls": call_count,
                "cache_key": cache_key,
            }
            updated[chunk_id] = row
            calls_done += call_count
            low_quality_count += int(bool(extracted.get("low_quality")))
            skipped_relationship_count += int(
                extracted.get("skipped_relationship_count", 0)
            )
            _write_jsonl(output_path, list(updated.values()))

        if position % 10 == 0 or position == len(chunks):
            remaining_estimate = estimate_llm_calls(
                chunks,
                max_gleaning=max_gleaning,
                cache_dir=cache_dir,
            )
            print(
                f"Extraction progress {position}/{len(chunks)}: {calls_done} LLM calls "
                f"completed; estimated "
                f"{remaining_estimate['total_calls_expected']}-"
                f"{remaining_estimate['total_calls_worst']} total calls remaining."
            )

    extractions = {
        chunk_id: {
            "entities": row.get("entities", []),
            "relationships": row.get("relationships", []),
            "low_quality": row.get("low_quality", False),
            "skipped_relationship_count": row.get("skipped_relationship_count", 0),
        }
        for chunk_id, row in updated.items()
    }
    return extractions, calls_done, low_quality_count, skipped_relationship_count


def estimate_llm_calls(
    chunks: list[dict[str, Any]],
    *,
    max_gleaning: int = config.GLEANING,
    cache_dir: Path | None = None,
    sample_community_count: int | None = None,
    sample_chunk_count: int | None = None,
) -> dict[str, int]:
    if max_gleaning < 0:
        raise ValueError("max_gleaning cannot be negative.")
    target_cache = cache_dir or config.GRAPH_CACHE_DIR / "extractions"
    uncached = 0
    cached_entities = 0
    for chunk in chunks:
        key = _cache_key(chunk, config.GENERATION_MODEL, "English", max_gleaning)
        path = target_cache / f"{key}.json"
        if not path.is_file():
            uncached += 1
            continue
        cached = json.loads(path.read_text(encoding="utf-8"))
        cached_entities += len(cached.get("entities", []))

    extraction_best = uncached * (max_gleaning + 1)
    extraction_worst = extraction_best * (EXTRACTION_REPAIR_RETRIES + 1)
    if sample_community_count is not None and sample_chunk_count:
        projected_communities = math.ceil(
            sample_community_count * len(chunks) / sample_chunk_count
        )
    else:
        projected_entities = cached_entities + uncached * ESTIMATED_ENTITIES_PER_UNCACHED_CHUNK
        projected_communities = math.ceil(projected_entities * 0.75)
    report_best = projected_communities * (COMMUNITY_REPORT_RETRIES + 1)
    report_expected = projected_communities
    return {
        "total_chunks": len(chunks),
        "uncached_chunks": uncached,
        "cached_entities": cached_entities,
        "estimated_communities": projected_communities,
        "extraction_calls_best": extraction_best,
        "extraction_calls_worst": extraction_worst,
        "report_calls_expected": report_expected,
        "report_calls_worst": report_best,
        "total_calls_expected": extraction_best + report_expected,
        "total_calls_worst": extraction_worst + report_best,
    }


def estimate_indexing_time(
    chunks: list[dict[str, Any]],
    sample_state: dict[str, Any],
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    steps = sample_state.get("steps", {})
    sample_chunks = max(1, int(sample_state.get("chunk_count", 0)))
    extraction_step = steps.get("extract", {})
    reports_step = steps.get("reports", {})
    chunk_step = steps.get("chunks", {})
    pilot_metrics = sample_state.get("pilot_metrics", {})
    sample_communities = int(steps.get("communities", {}).get("community_count", 0))
    cache_path = cache_dir or config.GRAPH_CACHE_DIR / "extractions"
    calls = estimate_llm_calls(
        chunks,
        cache_dir=cache_path,
        sample_community_count=sample_communities,
        sample_chunk_count=sample_chunks,
    )
    projected_communities = calls["estimated_communities"]
    extraction_seconds_per_chunk = float(extraction_step.get("seconds", 0)) / sample_chunks
    if extraction_seconds_per_chunk < 1:
        extraction_seconds_per_chunk = float(
            pilot_metrics.get("measured_extraction_seconds_per_chunk", 0)
        )
    embedding_seconds_per_chunk = float(chunk_step.get("seconds", 0)) / sample_chunks
    report_count = int(reports_step.get("report_count", 0))
    report_seconds_per_community = (
        float(reports_step.get("seconds", 0)) / report_count if report_count else 0
    )
    estimated_seconds = (
        extraction_seconds_per_chunk * len(chunks)
        + embedding_seconds_per_chunk * len(chunks)
        + report_seconds_per_community * projected_communities
    )
    completed_sample_calls = max(
        int(pilot_metrics.get("llm_calls", 0)),
        sum(
            int(item.get("llm_calls", 0)) for item in steps.values()
        ),
    )
    return {
        **calls,
        "completed_pilot_calls": completed_sample_calls,
        "full_index_calls_expected": (
            completed_sample_calls + calls["total_calls_expected"]
        ),
        "full_index_calls_worst": completed_sample_calls + calls["total_calls_worst"],
        "sample_chunks": sample_chunks,
        "sample_community_count": sample_communities,
        "measured_extraction_seconds_per_chunk": extraction_seconds_per_chunk,
        "measured_embedding_seconds_per_chunk": embedding_seconds_per_chunk,
        "measured_report_seconds_per_community": report_seconds_per_community,
        "estimated_seconds": estimated_seconds,
        "estimated_hours": estimated_seconds / 3600,
    }


def _pilot_snapshot(state: dict[str, Any]) -> dict[str, Any]:
    steps = {
        name: dict(step)
        for name, step in state.get("steps", {}).items()
    }
    sample_chunks = max(1, int(state.get("chunk_count", 0)))
    extraction_seconds_per_chunk = (
        float(steps.get("extract", {}).get("seconds", 0)) / sample_chunks
    )
    previous_pilot = state.get("pilot_metrics", {})
    if extraction_seconds_per_chunk < 1:
        extraction_seconds_per_chunk = _fallback_extraction_seconds_per_chunk(
            previous_pilot,
            steps,
            sample_chunks,
        )
    current_elapsed = sum(float(step.get("seconds", 0)) for step in steps.values())
    current_non_extraction = sum(
        float(steps.get(name, {}).get("seconds", 0))
        for name in ("chunks", "graph", "communities", "reports")
    )
    measured_elapsed = (
        current_non_extraction
        + extraction_seconds_per_chunk * sample_chunks
    )
    return {
        "chunk_count": int(state.get("chunk_count", 0)),
        "community_count": int(
            steps.get("communities", {}).get("community_count", 0)
        ),
        "llm_calls": sum(
            int(step.get("llm_calls", 0)) for step in steps.values()
        ),
        "embedding_requests": int(
            steps.get("chunks", {}).get("embedding_requests", 0)
        ),
        "elapsed_seconds": max(
            current_elapsed,
            float(previous_pilot.get("elapsed_seconds", 0)),
            measured_elapsed,
        ),
        "steps": steps,
        "measured_extraction_seconds_per_chunk": extraction_seconds_per_chunk,
    }


def _fallback_extraction_seconds_per_chunk(
    previous_pilot: dict[str, Any],
    current_steps: dict[str, Any],
    sample_chunks: int,
) -> float:
    previous_measurement = float(
        previous_pilot.get("measured_extraction_seconds_per_chunk", 0)
    )
    if previous_measurement > 0:
        return previous_measurement
    previous_elapsed_per_chunk = (
        float(previous_pilot.get("elapsed_seconds", 0))
        / max(1, int(previous_pilot.get("chunk_count", 0)))
    )
    current_non_extraction = (
        float(current_steps.get("chunks", {}).get("seconds", 0))
        + float(current_steps.get("graph", {}).get("seconds", 0))
        + float(current_steps.get("communities", {}).get("seconds", 0))
        + float(current_steps.get("reports", {}).get("seconds", 0))
    ) / max(1, sample_chunks)
    return max(0, previous_elapsed_per_chunk - current_non_extraction)


def _write_stats(
    client: Neo4jClient,
    run_stats: dict[str, Any],
    *,
    input_chunk_count: int,
) -> dict[str, Any]:
    graph = client.stats()
    community_rows = client.read_only_query(
        "MATCH (community:Community) "
        "RETURN community.paper_level AS paper_level, community.title AS title, "
        "community.summary AS summary, "
        "community.findings_json AS findings_json, community.low_quality AS low_quality"
    )
    level_stats: dict[str, dict[str, Any]] = {}
    for row in community_rows:
        level = str(row["paper_level"])
        item = level_stats.setdefault(
            level,
            {"community_count": 0, "report_tokens": 0, "low_quality_count": 0},
        )
        report_text = (
            str(row.get("title") or "")
            + " "
            + str(row.get("summary") or "")
            + " "
            + str(row.get("findings_json") or "")
        )
        item["community_count"] += 1
        item["report_tokens"] += count_tokens(report_text)
        item["low_quality_count"] += int(bool(row.get("low_quality")))

    token_rows = client.read_only_query(
        "MATCH (chunk:Chunk) RETURN sum(chunk.n_tokens) AS total_chunk_tokens"
    )
    total_chunk_tokens = int(token_rows[0].get("total_chunk_tokens") or 0) if token_rows else 0
    child_rows = client.read_only_query(
        "MATCH (:Community)-[relationship:CHILD_OF]->(:Community) "
        "RETURN count(relationship) AS count"
    )
    child_of_count = int(child_rows[0]["count"]) if child_rows else 0
    root_rows = client.read_only_query(
        "MATCH (community:Community) WHERE NOT (community)-[:CHILD_OF]->() "
        "RETURN count(community) AS count"
    )
    root_count = int(root_rows[0]["count"]) if root_rows else 0
    entity_rows = client.read_only_query(
        "MATCH (entity:Entity) WHERE NOT (entity)-[:IN_COMMUNITY]->() "
        "RETURN count(entity) AS count"
    )
    unassigned_entity_count = int(entity_rows[0]["count"]) if entity_rows else 0
    for item in level_stats.values():
        item["ratio_of_chunk_tokens"] = (
            item["report_tokens"] / total_chunk_tokens if total_chunk_tokens else 0
        )

    result = {
        **run_stats,
        "chunk_source": "paper600",
        "input_chunk_count": input_chunk_count,
        "total_chunk_tokens": total_chunk_tokens,
        "nodes": graph["nodes"],
        "relationships": graph["relationships"],
        "node_count": sum(graph["nodes"].values()),
        "edge_count": sum(graph["relationships"].values()),
        "communities_by_paper_level": level_stats,
        "community_count": graph["nodes"].get("Community", 0),
        "child_of_count": child_of_count,
        "community_root_count": root_count,
        "unassigned_entity_count": unassigned_entity_count,
        "isolated_entity_count": int(
            run_stats.get("steps", {}).get("communities", {}).get(
                "isolated_entity_count", 0
            )
        ),
        "connected_component_count": int(
            run_stats.get("steps", {}).get("communities", {}).get(
                "connected_component_count", 0
            )
        ),
        "largest_component_size": int(
            run_stats.get("steps", {}).get("communities", {}).get(
                "largest_component_size", 0
            )
        ),
        "low_quality_report_count": sum(
            item["low_quality_count"] for item in level_stats.values()
        ),
    }
    n_levels = len(level_stats)
    if n_levels >= 2:
        if child_of_count != graph["nodes"].get("Community", 0) - root_count:
            result.setdefault("warnings", []).append(
                "CHILD_OF count does not match the number of non-root communities."
            )
        c0 = level_stats.get("0", {}).get("community_count", 0)
        c1 = level_stats.get("1", {}).get("community_count", 0)
        if c0 >= c1:
            result.setdefault("warnings", []).append(
                "C0 is not smaller than C1; inspect the community hierarchy."
            )
    if unassigned_entity_count:
        result.setdefault("warnings", []).append(
            f"{unassigned_entity_count} entities have no community membership."
        )

    output_path = Path(config.ROOT_DIR) / "evaluate" / "results" / "graph_stats.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(output_path)
    return result


def run_pipeline(
    *,
    from_step: str = "chunks",
    limit_chunks: int | None = None,
    estimate_only: bool = False,
    client: Neo4jClient | None = None,
    embedder: Any | None = None,
    llm: Any | None = None,
) -> dict[str, Any]:
    if from_step not in STEPS:
        raise ValueError(f"from_step must be one of: {', '.join(STEPS)}.")
    if limit_chunks is not None and limit_chunks < 1:
        raise ValueError("--limit-chunks must be positive.")
    chunks = load_chunks()
    source_chunk_count = len(chunks)
    if limit_chunks is not None:
        chunks = chunks[:limit_chunks]
    fingerprint = _source_fingerprint(chunks)
    state_path = config.PROCESSED_DIR / "graph_index_state.json"
    state = _load_state(state_path)
    if estimate_only:
        estimate = estimate_llm_calls(chunks)
        return {"chunk_count": len(chunks), "estimate": estimate}

    owned_client = client is None
    graph_client = client or Neo4jClient()
    llm_client = llm or OllamaClient()
    embedder_client = embedder or OllamaEmbedder()
    try:
        graph_client.verify_connectivity()
        graph_client.ensure_schema()
        previous_fingerprint = state.get("source_fingerprint")
        if previous_fingerprint and previous_fingerprint != fingerprint:
            if from_step != "chunks":
                raise ValueError(
                    "The paper600 source changed; restart from --from-step chunks."
                )
            print("Paper600 source changed; replacing the previous graph before indexing.")
            pilot_metrics = state.get("pilot_metrics", {})
            if (
                int(state.get("chunk_count", 0)) <= 3
                and state.get("steps", {}).get("reports", {}).get("done")
            ):
                pilot_metrics = _pilot_snapshot(state)
            graph_client.reset_project_graph()
            state = {"steps": {}, "pilot_metrics": pilot_metrics}
        step = from_step if from_step != "chunks" else _resume_step(state, fingerprint)
        if step is None:
            result_path = Path(config.ROOT_DIR) / "evaluate" / "results" / "graph_stats.json"
            if result_path.is_file():
                return json.loads(result_path.read_text(encoding="utf-8"))
            step = "chunks"
        if step != "chunks":
            incomplete = STEPS.index(step)
            for prerequisite in STEPS[:incomplete]:
                if not state.get("steps", {}).get(prerequisite, {}).get("done"):
                    raise FileNotFoundError(
                        f"Index step {prerequisite} is incomplete; resume from that step."
                    )
        state["source_fingerprint"] = fingerprint
        state["chunk_source"] = "paper600"
        state["chunk_count"] = len(chunks)
        state.setdefault("steps", {})
        _save_state(state_path, state)

        if step == "chunks":
            started = time.perf_counter()
            print(f"Embedding and writing {len(chunks)} paper600 chunks.")
            written = _embed_and_write_chunks(graph_client, embedder_client, chunks)
            state["steps"]["chunks"] = {
                "done": True,
                "written": written,
                "seconds": time.perf_counter() - started,
                "embedding_requests": int(getattr(embedder_client, "calls", 0)),
            }
            _save_state(state_path, state)
            step = "extract"

        if step == "extract":
            started = time.perf_counter()
            extraction_path = config.GRAPH_CACHE_DIR / "extractions.jsonl"
            extractions, calls, low_quality, skipped = _extract_all(
                chunks,
                llm_client,
                config.GRAPH_CACHE_DIR / "extractions",
                extraction_path,
                config.GLEANING,
            )
            state["steps"]["extract"] = {
                "done": True,
                "extracted_chunks": len(extractions),
                "low_quality_chunks": low_quality,
                "skipped_relationship_count": skipped,
                "llm_calls": calls,
                "seconds": time.perf_counter() - started,
            }
            _save_state(state_path, state)
            step = "graph"
        else:
            extraction_path = config.GRAPH_CACHE_DIR / "extractions.jsonl"
            rows = _read_jsonl(extraction_path)
            extractions = {
                row["chunk_id"]: {
                    "entities": row.get("entities", []),
                    "relationships": row.get("relationships", []),
                    "low_quality": row.get("low_quality", False),
                    "skipped_relationship_count": row.get(
                        "skipped_relationship_count", 0
                    ),
                }
                for row in rows
                if row.get("chunk_id") in {str(chunk["chunk_id"]) for chunk in chunks}
            }
            if len(extractions) != len(chunks):
                raise FileNotFoundError(
                    "Extraction cache does not contain every source chunk; resume from extract."
                )

        if step == "graph":
            started = time.perf_counter()
            graph_data = merge_extractions(extractions)
            graph_result = write_graph(graph_client, graph_data)
            state["steps"]["graph"] = {
                "done": True,
                **graph_result,
                "seconds": time.perf_counter() - started,
            }
            _save_state(state_path, state)
            step = "communities"

        if step == "communities":
            started = time.perf_counter()
            community_result = build_communities(
                graph_client,
                max_community_size=config.MAX_COMMUNITY_SIZE,
                max_levels=config.MAX_COMMUNITY_LEVEL,
            )
            state["steps"]["communities"] = {
                "done": True,
                **community_result,
                "seconds": time.perf_counter() - started,
            }
            _save_state(state_path, state)
            step = "reports"

        if step == "reports":
            started = time.perf_counter()
            report_result = generate_community_reports(
                graph_client,
                llm_client,
                ctx_tokens=report_context_budget(config.CTX_TOKENS),
            )
            state["steps"]["reports"] = {
                "done": True,
                **report_result,
                "seconds": time.perf_counter() - started,
            }
            _save_state(state_path, state)

        if limit_chunks is not None and len(chunks) < source_chunk_count:
            previous_pilot = state.get("pilot_metrics", {})
            state["pilot_metrics"] = _pilot_snapshot(state)
            if (
                state["pilot_metrics"]["measured_extraction_seconds_per_chunk"] < 1
                and previous_pilot.get("elapsed_seconds")
            ):
                state["pilot_metrics"]["measured_extraction_seconds_per_chunk"] = (
                    _fallback_extraction_seconds_per_chunk(
                        previous_pilot,
                        state["steps"],
                        int(state["pilot_metrics"]["chunk_count"]),
                    )
                )
            _save_state(state_path, state)

        pilot_metrics = state.get("pilot_metrics", {})
        current_run_seconds = sum(
            float(item.get("seconds", 0)) for item in state["steps"].values()
        )
        total_elapsed_seconds = (
            max(current_run_seconds, float(pilot_metrics.get("elapsed_seconds", 0)))
            if limit_chunks is not None and len(chunks) < source_chunk_count
            else current_run_seconds + float(pilot_metrics.get("elapsed_seconds", 0))
        )
        result = _write_stats(
            graph_client,
            {
                "embedding_model": config.EMBEDDING_MODEL,
                "generation_model": config.GENERATION_MODEL,
                "embedding_requests": int(
                    getattr(embedder_client, "calls", 0)
                    + pilot_metrics.get("embedding_requests", 0)
                ),
                "llm_calls": sum(
                    int(item.get("llm_calls", 0))
                    for item in state["steps"].values()
                ),
                "elapsed_seconds": total_elapsed_seconds,
                "pilot_metrics": pilot_metrics,
                "current_run_seconds": current_run_seconds,
                "steps": state["steps"],
            },
            input_chunk_count=len(chunks),
        )
        print(
            f"Index complete: {result['node_count']} nodes, {result['edge_count']} edges, "
            f"{result['community_count']} communities, "
            f"{result['low_quality_report_count']} low-quality reports."
        )
        return result
    finally:
        if owned_client:
            graph_client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the podcast GraphRAG index from paper600 chunks."
    )
    parser.add_argument("--from-step", choices=STEPS, default="chunks")
    parser.add_argument("--limit-chunks", type=int)
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Estimate remaining LLM calls without connecting to Ollama or Neo4j.",
    )
    parser.add_argument(
        "--estimate-time",
        action="store_true",
        help="Estimate full-index time using a completed three-chunk pilot.",
    )
    args = parser.parse_args(argv)
    try:
        if args.estimate_time:
            all_chunks = load_chunks()
            pilot_state = _load_state(
                config.PROCESSED_DIR / "graph_index_state.json"
            )
            result = estimate_indexing_time(all_chunks, pilot_state)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        result = run_pipeline(
            from_step=args.from_step,
            limit_chunks=args.limit_chunks,
            estimate_only=args.estimate_only,
        )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as error:
        print(f"Indexing failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
