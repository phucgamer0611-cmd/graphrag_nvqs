"""Điều phối các bước lập chỉ mục có thể tiếp tục sau gián đoạn."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import config
from backend.graph.neo4j_client import Neo4jClient
from backend.indexing.build_graph import merge_extractions, write_graph
from backend.indexing.communities import build_communities
from backend.indexing.extract import EXTRACTION_REPAIR_RETRIES, _cache_key, extract_chunk
from backend.indexing.reports import COMMUNITY_REPORT_RETRIES, generate_community_reports
from backend.llm.ollama_client import OllamaClient
from data.src.embeddings import OllamaEmbedder

STEPS = ("chunks", "extract", "graph", "communities", "reports")
ESTIMATED_ENTITIES_PER_CHUNK = 10


def load_chunks(chunk_mode: str = config.GRAPH_CHUNKS) -> list[dict[str, Any]]:
    filenames = {
        "selected": config.PROCESSED_DIR / "chunks.jsonl",
        "paper600": config.PROCESSED_DIR / "chunks_paper600.jsonl",
    }
    if chunk_mode not in filenames:
        raise ValueError("GRAPH_CHUNKS phải là 'selected' hoặc 'paper600'.")
    path = filenames[chunk_mode]
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy chunk đầu vào: {path}")
    with path.open(encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]
    if not chunks:
        raise ValueError(f"Tệp chunk không có dữ liệu: {path}")
    return chunks


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Chưa có tệp trạng thái {path}. Hãy chạy từ bước chunks.")
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"JSONL lỗi tại {path}, dòng {line_number}: {error}") from error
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
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"File trạng thái pipeline không hợp lệ: {error}") from error
    if not isinstance(value, dict) or not isinstance(value.get("steps", {}), dict):
        raise ValueError("Cấu trúc graph_index_state.json không hợp lệ.")
    value.setdefault("steps", {})
    return value


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _resume_step(requested_step: str, state: dict[str, Any], source_changed: bool) -> str:
    if requested_step != "chunks" or source_changed:
        return requested_step
    steps = state.get("steps", {})
    for step, prerequisite in (
        ("reports", "communities"),
        ("communities", "graph"),
        ("graph", "extract"),
    ):
        if steps.get(prerequisite, {}).get("done") and not steps.get(step, {}).get("done"):
            print(f"Phát hiện bước {step} chưa hoàn tất; tự tiếp tục từ bước này.")
            return step
    return requested_step


def _read_extractions(path: Path, chunk_ids: set[str]) -> dict[str, dict[str, Any]]:
    return {
        row["chunk_id"]: {"entities": row["entities"], "relationships": row["relationships"]}
        for row in _read_jsonl(path)
        if row.get("chunk_id") in chunk_ids
    }


def estimate_llm_calls(
    chunks: list[dict[str, Any]],
    *,
    from_step: str = "chunks",
    max_gleaning: int = config.GLEANING,
    cache_dir: Path | None = None,
) -> dict[str, int]:
    if from_step not in STEPS:
        raise ValueError(f"from_step phải thuộc: {', '.join(STEPS)}.")
    if max_gleaning < 0:
        raise ValueError("max_gleaning không được nhỏ hơn 0.")
    cache_path = cache_dir or config.GRAPH_CACHE_DIR / "extractions"
    uncached = 0
    cached_entity_count = 0
    if STEPS.index(from_step) <= STEPS.index("extract"):
        for chunk in chunks:
            key = _cache_key(chunk, config.GENERATION_MODEL, "Vietnamese", max_gleaning)
            path = cache_path / f"{key}.json"
            if not path.is_file():
                uncached += 1
            else:
                cached_entity_count += len(
                    json.loads(path.read_text(encoding="utf-8")).get("entities", [])
                )
    elif cache_path.exists():
        for chunk in chunks:
            key = _cache_key(chunk, config.GENERATION_MODEL, "Vietnamese", max_gleaning)
            path = cache_path / f"{key}.json"
            if path.is_file():
                cached_entity_count += len(
                    json.loads(path.read_text(encoding="utf-8")).get("entities", [])
                )
    estimated_extraction_calls = uncached * (max_gleaning + 1)
    extraction_call_upper_bound = estimated_extraction_calls * (EXTRACTION_REPAIR_RETRIES + 1)
    if STEPS.index(from_step) <= STEPS.index("reports"):
        estimated_communities = max(
            1,
            cached_entity_count + uncached * ESTIMATED_ENTITIES_PER_CHUNK,
        )
        report_calls = estimated_communities
        report_call_upper_bound = report_calls * (COMMUNITY_REPORT_RETRIES + 1)
    else:
        report_calls = 0
        report_call_upper_bound = 0
    return {
        "chunks_to_extract": uncached,
        "estimated_extraction_calls": estimated_extraction_calls,
        "extraction_call_upper_bound": extraction_call_upper_bound,
        "estimated_report_calls": report_calls,
        "estimated_total_calls": estimated_extraction_calls + report_calls,
        "report_call_upper_bound": report_call_upper_bound,
        "llm_call_upper_bound": extraction_call_upper_bound + report_call_upper_bound,
    }


def _embed_and_write_chunks(
    client: Neo4jClient,
    embedder: OllamaEmbedder,
    chunks: list[dict[str, Any]],
) -> int:
    embeddings = embedder.embed([chunk["text"] for chunk in chunks])
    if len(embeddings) != len(chunks):
        raise RuntimeError("Số vector trả về không khớp số chunk.")
    rows = []
    for chunk, embedding in zip(chunks, embeddings):
        rows.append(
            {
                "chunk_id": chunk["chunk_id"],
                "dieu": str(chunk["dieu"]),
                "title": chunk.get("title", ""),
                "chuong": chunk.get("chuong", ""),
                "khoan": str(chunk.get("khoan", "")),
                "text": chunk["text"],
                "n_tokens_est": int(chunk.get("n_tokens_est", 0)),
                "embedding": [float(value) for value in embedding],
                "chunk_source": config.GRAPH_CHUNKS,
            }
        )
    query = """
    UNWIND $rows AS row
    MERGE (chunk:Chunk {chunk_id: row.chunk_id})
    SET chunk.dieu = row.dieu, chunk.title = row.title, chunk.chuong = row.chuong,
        chunk.khoan = row.khoan, chunk.text = row.text,
        chunk.n_tokens_est = row.n_tokens_est, chunk.embedding = row.embedding,
        chunk.chunk_source = row.chunk_source
    """
    return client.write_batch(query, rows, batch_size=32)


def _extract_all(
    chunks: list[dict[str, Any]],
    llm: OllamaClient,
    cache_dir: Path,
    output_path: Path,
    error_path: Path,
    max_gleaning: int,
) -> tuple[dict[str, dict[str, Any]], int, int, int]:
    existing_rows = _read_jsonl(output_path) if output_path.is_file() else []
    existing = {row["chunk_id"]: row for row in existing_rows}
    errors_by_chunk = {
        row["chunk_id"]: row
        for row in (_read_jsonl(error_path) if error_path.is_file() else [])
    }
    updated = dict(existing)
    chunk_ids = {str(chunk["chunk_id"]) for chunk in chunks}
    calls_done = sum(
        int(row.get("llm_calls", 0))
        for chunk_id, row in existing.items()
        if chunk_id in chunk_ids
    ) + sum(
        int(row.get("llm_calls", 0))
        for chunk_id, row in errors_by_chunk.items()
        if chunk_id in chunk_ids
    )
    for index, chunk in enumerate(chunks, start=1):
        chunk_id = str(chunk["chunk_id"])
        cache_key = _cache_key(
            chunk,
            str(getattr(llm, "model", llm.__class__.__name__)),
            "Vietnamese",
            max_gleaning,
        )
        cache_path_for_chunk = cache_dir / f"{cache_key}.json"
        previous = existing.get(chunk_id, {})
        if previous.get("cache_key") == cache_key and cache_path_for_chunk.is_file():
            print(f"Trích xuất {index}/{len(chunks)}: bỏ qua {chunk_id}, đã có trạng thái.")
        else:
            print(f"Trích xuất {index}/{len(chunks)}: {chunk_id}")
            updated.pop(chunk_id, None)
            calls_before = llm.calls
            previous_calls = int(previous.get("llm_calls", 0)) + int(
                errors_by_chunk.get(chunk_id, {}).get("llm_calls", 0)
            )
            try:
                extracted = extract_chunk(
                    chunk,
                    llm,
                    max_gleaning=max_gleaning,
                    cache_dir=cache_dir,
                )
            except (RuntimeError, ValueError, OSError) as error:
                calls_for_chunk = llm.calls - calls_before
                calls_done += calls_for_chunk
                errors_by_chunk[chunk_id] = {
                    "chunk_id": chunk_id,
                    "error": str(error),
                    "llm_calls": previous_calls + calls_for_chunk,
                }
                _write_jsonl(error_path, list(errors_by_chunk.values()))
            else:
                calls_for_chunk = llm.calls - calls_before
                calls_done += calls_for_chunk
                skipped_relationship_count = int(extracted.get("skipped_relationship_count", 0))
                if skipped_relationship_count:
                    print(
                        f"Chunk {chunk_id}: bỏ qua {skipped_relationship_count} quan hệ "
                        "không hợp lệ; giữ lại phần trích xuất còn lại."
                    )
                updated[chunk_id] = {
                    "chunk_id": chunk_id,
                    **extracted,
                    "llm_calls": previous_calls + calls_for_chunk,
                    "cache_key": cache_key,
                }
                errors_by_chunk.pop(chunk_id, None)
                _write_jsonl(error_path, list(errors_by_chunk.values()))
            _write_jsonl(output_path, list(updated.values()))
        if index % 10 == 0 or index == len(chunks):
            estimate = estimate_llm_calls(chunks, max_gleaning=max_gleaning, cache_dir=cache_dir)
            print(
                f"Tiến độ chunk {index}/{len(chunks)}: LLM đã chạy {calls_done}; "
                f"ước tính còn {estimate['estimated_total_calls']}-"
                f"{estimate['llm_call_upper_bound']} lượt "
                f"(trích xuất còn tối đa {estimate['extraction_call_upper_bound']}, "
                f"báo cáo cộng đồng khoảng {estimate['estimated_report_calls']}-"
                f"{estimate['report_call_upper_bound']})."
            )
    skipped_relationships = sum(
        int(updated[chunk_id].get("skipped_relationship_count", 0))
        for chunk_id in chunk_ids
        if chunk_id in updated
    )
    return (
        {
            chunk_id: {"entities": row["entities"], "relationships": row["relationships"]}
            for chunk_id, row in updated.items()
            if chunk_id in chunk_ids
        },
        len(errors_by_chunk),
        calls_done,
        skipped_relationships,
    )


def _write_stats(client: Neo4jClient, stats: dict[str, Any]) -> None:
    graph_stats = client.stats()
    community_rows = client.read_only_query(
        "MATCH (community:Community) RETURN community.level AS level, count(*) AS count ORDER BY level"
    )
    stats.update(
        {
            "chunk_count": graph_stats["nodes"].get("Chunk", 0),
            "entity_count": graph_stats["nodes"].get("Entity", 0),
            "relationship_count": sum(graph_stats["relationships"].values()),
            "relationships_by_type": graph_stats["relationships"],
            "community_count": graph_stats["nodes"].get("Community", 0),
            "communities_by_level": {str(row["level"]): row["count"] for row in community_rows},
            "graph_algorithm": sorted(set(stats.get("graph_algorithm", "").split(", ")) - {""}),
        }
    )
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (config.PROCESSED_DIR / "graph_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run_pipeline(
    *,
    from_step: str = "chunks",
    limit_chunks: int | None = None,
    yes: bool = False,
    estimate_only: bool = False,
    client: Neo4jClient | None = None,
    embedder: Any | None = None,
    llm: Any | None = None,
) -> dict[str, Any]:
    if from_step not in STEPS:
        raise ValueError(f"from_step phải thuộc: {', '.join(STEPS)}.")
    if limit_chunks is not None and limit_chunks < 1:
        raise ValueError("--limit-chunks phải lớn hơn 0.")
    chunks = load_chunks()
    if limit_chunks is not None:
        chunks = chunks[:limit_chunks]
    state_path = config.PROCESSED_DIR / "graph_index_state.json"
    state = _load_state(state_path)
    previous_source = state.get("steps", {}).get("chunks", {}).get("source")
    source_changed = bool(previous_source and previous_source != config.GRAPH_CHUNKS)
    from_step = _resume_step(from_step, state, source_changed)
    step_index = STEPS.index(from_step)
    if source_changed and from_step != "chunks":
        raise ValueError(
            f"Nguồn chunk đã đổi từ {previous_source} sang {config.GRAPH_CHUNKS}; "
            "hãy chạy lại từ đầu để tránh trộn dữ liệu."
        )
    extraction_path = config.PROCESSED_DIR / "graph_extractions.jsonl"
    chunk_ids = {str(chunk["chunk_id"]) for chunk in chunks}
    resumed_extractions: dict[str, dict[str, Any]] | None = None
    if step_index > STEPS.index("extract"):
        resumed_extractions = _read_extractions(extraction_path, chunk_ids)
        if set(resumed_extractions) != chunk_ids:
            missing = sorted(chunk_ids - set(resumed_extractions))
            raise FileNotFoundError(
                f"Thiếu kết quả trích xuất cho {len(missing)} chunk. Hãy chạy lại từ bước extract."
            )
    if step_index > STEPS.index("graph") and not state.get("steps", {}).get("graph", {}).get("done"):
        raise FileNotFoundError("Chưa hoàn thành bước graph. Hãy chạy pipeline từ --from-step graph.")
    if step_index > STEPS.index("communities") and not state.get("steps", {}).get("communities", {}).get("done"):
        raise FileNotFoundError("Chưa hoàn thành bước communities. Hãy chạy pipeline từ --from-step communities.")
    estimate = estimate_llm_calls(chunks, from_step=from_step)
    print(
        "Ước lượng lượt gọi LLM trước khi chạy: "
        f"trích xuất khoảng {estimate['estimated_extraction_calls']}-"
        f"{estimate['extraction_call_upper_bound']}, "
        f"tóm tắt cộng đồng khoảng {estimate['estimated_report_calls']} lần nếu hợp lệ ngay "
        f"(tối đa khoảng {estimate['report_call_upper_bound']} nếu cần 2 lần sửa), "
        f"tổng khoảng {estimate['estimated_total_calls']}-{estimate['llm_call_upper_bound']}."
    )
    if estimate["llm_call_upper_bound"] > 200 and not yes and not estimate_only:
        raise ValueError(
            "Ước lượng vượt 200 lượt gọi LLM. Xem ước lượng rồi chạy lại với --yes để xác nhận."
        )
    if estimate_only:
        return {"estimate": estimate, "chunk_count": len(chunks)}

    owned_client = client is None
    graph_client = client or Neo4jClient()
    llm_client = llm or OllamaClient()
    vector_client = embedder or OllamaEmbedder()
    errors_path = config.PROCESSED_DIR / "extract_errors.jsonl"
    started = time.perf_counter()
    error_count = 0
    community_result: dict[str, Any] = {}
    report_result: dict[str, Any] = {}

    try:
        graph_client.verify_connectivity()
        if source_changed:
            print(
                f"Nguồn chunk đổi từ {previous_source} sang {config.GRAPH_CHUNKS}; "
                "xóa đồ thị cũ để không trộn dữ liệu."
            )
            graph_client.reset_project_graph()
            state = {"steps": {}}
            _save_state(state_path, state)
        graph_client.ensure_schema()
        if step_index <= STEPS.index("chunks"):
            started_step = time.perf_counter()
            print(f"Đang nhúng và ghi {len(chunks)} chunk vào Neo4j.")
            written = _embed_and_write_chunks(graph_client, vector_client, chunks)
            state["steps"]["chunks"] = {
                "done": True,
                "written": written,
                "seconds": time.perf_counter() - started_step,
                "embedding_requests": vector_client.calls,
                "source": config.GRAPH_CHUNKS,
            }
            _save_state(state_path, state)

        extractions: dict[str, dict[str, Any]] = {}
        if step_index <= STEPS.index("extract"):
            started_step = time.perf_counter()
            (
                extractions,
                error_count,
                extraction_calls_total,
                skipped_relationship_count,
            ) = _extract_all(
                chunks,
                llm_client,
                config.GRAPH_CACHE_DIR / "extractions",
                extraction_path,
                errors_path,
                config.GLEANING,
            )
            state["steps"]["extract"] = {
                "done": True,
                "extracted_chunks": len(extractions),
                "error_count": error_count,
                "llm_calls": extraction_calls_total,
                "skipped_relationship_count": skipped_relationship_count,
                "seconds": time.perf_counter() - started_step,
            }
            _save_state(state_path, state)
        else:
            extractions = resumed_extractions or {}

        if step_index <= STEPS.index("graph"):
            started_step = time.perf_counter()
            graph_data = merge_extractions(extractions)
            graph_result = write_graph(graph_client, graph_data)
            state["steps"]["graph"] = {
                "done": True,
                **graph_result,
                "seconds": time.perf_counter() - started_step,
            }
            _save_state(state_path, state)

        if step_index <= STEPS.index("communities"):
            started_step = time.perf_counter()
            community_result = build_communities(
                graph_client,
                max_community_size=config.MAX_COMMUNITY_SIZE,
                max_levels=config.MAX_COMMUNITY_LEVEL,
            )
            state["steps"]["communities"] = {
                "done": True,
                **community_result,
                "seconds": time.perf_counter() - started_step,
            }
            _save_state(state_path, state)

        if step_index <= STEPS.index("reports"):
            started_step = time.perf_counter()
            report_result = generate_community_reports(
                graph_client,
                llm_client,
                ctx_tokens=config.CTX_TOKENS,
            )
            state["steps"]["reports"] = {
                "done": True,
                **report_result,
                "seconds": time.perf_counter() - started_step,
            }
            _save_state(state_path, state)

        relevant_errors = [
            row for row in (_read_jsonl(errors_path) if errors_path.is_file() else [])
            if row.get("chunk_id") in chunk_ids
        ]
        error_count = len({row["chunk_id"] for row in relevant_errors})
        stats = {
            "chunk_source": config.GRAPH_CHUNKS,
            "input_chunk_count": len(chunks),
            "embedding_model": config.EMBEDDING_MODEL,
            "generation_model": config.GENERATION_MODEL,
            "embedding_requests": vector_client.calls,
            "llm_calls": sum(
                int(step.get("llm_calls", 0)) for step in state["steps"].values()
            ),
            "elapsed_seconds": sum(
                float(step.get("seconds", 0)) for step in state["steps"].values()
            ),
            "current_run_seconds": time.perf_counter() - started,
            "extract_error_count": error_count,
            "extract_error_ratio": error_count / len(chunks) if chunks else 0,
            "low_quality_report_count": report_result.get(
                "low_quality_report_count",
                state["steps"].get("reports", {}).get("low_quality_report_count", 0),
            ),
            "skipped_extraction_relationships": state["steps"].get("extract", {}).get(
                "skipped_relationship_count", 0
            ),
            "report_tokens_by_level": report_result.get("report_tokens_by_level", {}),
            "graph_algorithm": community_result.get("algorithm")
            or state["steps"].get("communities", {}).get("algorithm", ""),
            "steps": state["steps"],
        }
        _write_stats(graph_client, stats)
        return stats
    finally:
        if owned_client:
            graph_client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lập chỉ mục GraphRAG có thể tiếp tục từ bước đã lưu.")
    parser.add_argument("--from-step", choices=STEPS, default="chunks")
    parser.add_argument("--limit-chunks", type=int)
    parser.add_argument("--yes", action="store_true", help="Xác nhận chạy khi ước lượng vượt 200 lượt gọi LLM.")
    parser.add_argument("--estimate-only", action="store_true", help="Chỉ in ước lượng, không kết nối dịch vụ.")
    args = parser.parse_args(argv)
    try:
        result = run_pipeline(
            from_step=args.from_step,
            limit_chunks=args.limit_chunks,
            yes=args.yes,
            estimate_only=args.estimate_only,
        )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as error:
        print(f"Lỗi: {error}", file=sys.stderr)
        return 2
    if args.estimate_only:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("Đã hoàn thành lập chỉ mục:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
