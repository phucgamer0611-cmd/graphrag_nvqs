"""Podcast data, chunk evaluation and question-answering routes."""

import csv
import html
import json
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import markdown
from flask import Blueprint, current_app, jsonify, render_template, request, send_from_directory

from backend.service import Answer, CONDITIONS, get_service

main = Blueprint("main", __name__)


def _service():
    if current_app.config["USE_FAKE_SERVICE"]:
        from backend.fake_service import FakeService

        return FakeService()
    return get_service()


def _load_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as error:
        return None, str(error)


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    if not path.is_file():
        return [], None
    try:
        with path.open(encoding="utf-8") as file:
            return [json.loads(line) for line in file if line.strip()], None
    except (OSError, json.JSONDecodeError) as error:
        return [], str(error)


def _data_status() -> list[dict[str, str]]:
    processed_dir = Path(current_app.config["PROCESSED_DIR"])
    eda_dir = Path(current_app.config["EDA_DIR"])
    eval_dir = Path(current_app.config["CHUNK_EVAL_DIR"])
    steps = []
    for label, path, command in (
        ("Tập podcast", processed_dir / "documents.jsonl", "python -m data.src.load_data"),
        ("Phân tích dữ liệu", eda_dir / "eda_stats.json", "python -m data.src.eda"),
        ("Kích thước chunk", eval_dir / "selection.json", "python -m data.src.eval_chunk_size"),
        ("Dữ liệu chunk", processed_dir / "chunks.jsonl", "python -m data.src.build_chunks"),
    ):
        _, error = _load_jsonl(path) if path.suffix == ".jsonl" else _load_json(path)
        if error:
            state, guidance = "lỗi", f"Kiểm tra tệp kết quả: {error}"
        elif path.is_file():
            state, guidance = "xong", str(path)
        else:
            state, guidance = "chưa làm", f"Chạy lệnh: {command}"
        steps.append({"label": label, "state": state, "guidance": guidance})
    try:
        status = _service().status()
        neo4j = status.get("neo4j", "down")
        steps.append(
            {
                "label": "Neo4j",
                "state": "xong" if neo4j == "ok" else "lỗi",
                "guidance": "Đã kết nối." if neo4j == "ok" else "Kiểm tra Docker và cấu hình Neo4j.",
            }
        )
    except NotImplementedError:
        steps.append(
            {
                "label": "Neo4j",
                "state": "chưa làm",
                "guidance": "Chưa cấu hình lập chỉ mục đồ thị và dịch vụ Neo4j.",
            }
        )
    return steps


@main.get("/")
def index():
    return render_template("index.html", statuses=_data_status())


@main.get("/data")
def data_page():
    processed_dir = Path(current_app.config["PROCESSED_DIR"])
    eda_dir = Path(current_app.config["EDA_DIR"])
    stats, stats_error = _load_json(eda_dir / "eda_stats.json")
    documents, documents_error = _load_jsonl(processed_dir / "documents.jsonl")
    report_path = eda_dir / "eda_report.md"
    report_html = ""
    report_error = None
    if report_path.is_file():
        try:
            report_html = markdown.markdown(
                html.escape(report_path.read_text(encoding="utf-8")),
                extensions=["tables"],
            )
        except OSError as error:
            report_error = str(error)

    doc_id = request.args.get("doc_id", "").strip()
    if doc_id:
        preview = [document for document in documents if document.get("doc_id") == doc_id]
        search_message = "" if preview else f"Không tìm thấy tập {doc_id}."
    else:
        preview = documents[:5]
        search_message = ""

    messages = []
    if stats is None:
        messages.append(
            "Chưa có thống kê EDA."
            if not stats_error
            else f"Không đọc được thống kê EDA: {stats_error}"
        )
    if not report_html:
        messages.append(
            "Chưa có báo cáo EDA."
            if not report_error
            else f"Không đọc được báo cáo EDA: {report_error}"
        )
    if not documents:
        messages.append(
            "Chưa có dữ liệu tập podcast."
            if not documents_error
            else f"Không đọc được dữ liệu podcast: {documents_error}"
        )
    return render_template(
        "data.html",
        stats=stats or {},
        report_html=report_html,
        documents=preview,
        messages=messages,
        doc_id=doc_id,
        search_message=search_message,
    )


@main.get("/data/figures/<path:filename>")
def data_figure(filename: str):
    return send_from_directory(Path(current_app.config["EDA_DIR"]) / "figures", filename)


@main.get("/chunk-size")
def chunk_size_page():
    eval_dir = Path(current_app.config["CHUNK_EVAL_DIR"])
    processed_dir = Path(current_app.config["PROCESSED_DIR"])
    selection, selection_error = _load_json(eval_dir / "selection.json")
    results_path = eval_dir / "results.csv"
    results = []
    results_error = None
    if results_path.is_file():
        try:
            with results_path.open(encoding="utf-8-sig", newline="") as file:
                results = list(csv.DictReader(file))
        except OSError as error:
            results_error = str(error)
    try:
        selected_k = int(request.args.get("k", (selection or {}).get("k", 4)))
    except (TypeError, ValueError):
        selected_k = 4
    filtered_results = [row for row in results if row.get("k") == str(selected_k)]
    doc_id = request.args.get("doc_id", "").strip()
    chunks, chunks_error = _load_jsonl(processed_dir / "chunks.jsonl")
    episode_chunks = [
        chunk for chunk in chunks if doc_id and chunk.get("doc_id") == doc_id
    ]

    messages = []
    if not results:
        messages.append(
            "Chưa có kết quả đánh giá chunk."
            if not results_error
            else f"Không đọc được results.csv: {results_error}"
        )
    if selection is None:
        messages.append(
            "Chưa chọn kích thước chunk."
            if not selection_error
            else f"Không đọc được selection.json: {selection_error}"
        )
    if chunks_error:
        messages.append(f"Không đọc được chunks.jsonl: {chunks_error}")
    elif not chunks:
        messages.append("Chưa tạo chunks.jsonl.")
    if doc_id and chunks and not episode_chunks:
        messages.append(f"Không tìm thấy chunk của {doc_id}.")
    return render_template(
        "chunk_size.html",
        selection=selection or {},
        rows=filtered_results,
        selected_k=selected_k,
        doc_id=doc_id,
        episode_chunks=episode_chunks,
        messages=messages,
    )


@main.get("/chunk-size/figures/<path:filename>")
def chunk_figure(filename: str):
    return send_from_directory(
        Path(current_app.config["CHUNK_EVAL_DIR"]) / "figures",
        filename,
    )


@main.route("/ask", methods=["GET", "POST"])
def ask_page():
    question = ""
    answers = []
    notice = ""
    if request.method == "POST":
        question = request.form.get("question", "").strip()
        if not question:
            notice = "Hãy nhập câu hỏi trước khi gửi."
        else:
            try:
                service = _service()
                conditions = service.available_conditions()
                executor = ThreadPoolExecutor(
                    max_workers=min(3, len(conditions) or 1)
                )
                futures = {
                    executor.submit(service.answer, condition, question): condition
                    for condition in conditions
                }
                try:
                    completed, pending = wait(
                        futures,
                        timeout=current_app.config["ASK_TIMEOUT_SECONDS"],
                    )
                    answers = [
                        future.result()
                        for future in futures
                        if future in completed
                    ]
                    for future in pending:
                        condition = futures[future]
                        future.cancel()
                        answers.append(
                            Answer(
                                condition=condition,
                                question=question,
                                text="",
                                ctx_tokens=0,
                                llm_calls=0,
                                seconds=float(current_app.config["ASK_TIMEOUT_SECONDS"]),
                                error=(
                                    "Hết thời gian chờ. Tác vụ đang chạy ở máy chủ có thể "
                                    "tiếp tục cho tới khi mô hình trả lời."
                                ),
                            )
                        )
                finally:
                    executor.shutdown(wait=False, cancel_futures=True)
            except NotImplementedError:
                notice = "Dịch vụ hỏi đáp thật chưa được cài đặt. Bật USE_FAKE_SERVICE=1 để xem dữ liệu minh họa."
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return render_template(
            "_answer_results.html",
            answers=answers,
            notice=notice,
        )
    return render_template(
        "ask.html",
        question=question,
        answers=answers,
        conditions=CONDITIONS,
        notice=notice,
        timeout_seconds=current_app.config["ASK_TIMEOUT_SECONDS"],
    )


@main.get("/healthz")
def healthz():
    try:
        status = _service().status()
    except NotImplementedError:
        status = {"neo4j": "not_implemented", "ollama": "not_implemented", "index": "missing"}
    return jsonify({"status": "ok", **status})


def _community_graph_svg(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> str:
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(row["entity_id"] for row in entities)
    graph.add_edges_from(
        (row["source_id"], row["target_id"]) for row in relationships
    )
    if not graph.nodes:
        return ""
    positions = nx.spring_layout(graph, seed=42, scale=170)
    width, height, margin = 600, 400, 30
    min_x = min(float(position[0]) for position in positions.values())
    max_x = max(float(position[0]) for position in positions.values())
    min_y = min(float(position[1]) for position in positions.values())
    max_y = max(float(position[1]) for position in positions.values())

    def point(entity_id: str) -> tuple[float, float]:
        x, y = positions[entity_id]
        px = margin + (float(x) - min_x) / (max_x - min_x or 1) * (width - 2 * margin)
        py = margin + (float(y) - min_y) / (max_y - min_y or 1) * (height - 2 * margin)
        return px, py

    lines = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Đồ thị thực thể của cộng đồng">'
    ]
    for relation in relationships:
        if relation["source_id"] not in positions or relation["target_id"] not in positions:
            continue
        x1, y1 = point(relation["source_id"])
        x2, y2 = point(relation["target_id"])
        lines.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            'stroke="#9aa8bb" stroke-width="1.5"/>'
        )
    names = {row["entity_id"]: str(row["name"]) for row in entities}
    for entity_id in graph.nodes:
        x, y = point(entity_id)
        label = html.escape(names.get(entity_id, entity_id)[:24])
        lines.append(
            f'<g><title>{html.escape(names.get(entity_id, entity_id))}</title>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="#245c9c"/>'
            f'<text x="{x + 10:.1f}" y="{y + 4:.1f}" font-size="11">{label}</text></g>'
        )
    lines.append("</svg>")
    return "".join(lines)


@main.get("/graph")
def graph_page():
    stats, stats_error = _load_json(Path(current_app.config["GRAPH_STATS_PATH"]))
    levels = sorted(
        (int(level) for level in (stats or {}).get("communities_by_paper_level", {}))
    )
    try:
        selected_level = int(request.args.get("level", levels[0] if levels else 0))
    except (TypeError, ValueError):
        selected_level = 0
    if selected_level not in levels:
        selected_level = levels[0] if levels else 0

    communities = []
    selected_community = None
    entities = []
    relationships = []
    entity_matches = []
    graph_svg = ""
    messages = []
    if stats is None:
        messages.append(
            "Chưa có thống kê đồ thị."
            if not stats_error
            else f"Không đọc được thống kê đồ thị: {stats_error}"
        )
    else:
        from neo4j.exceptions import Neo4jError

        from backend.graph.neo4j_client import Neo4jClient
        from backend.indexing.communities import communities_at_level

        try:
            with Neo4jClient() as client:
                communities = communities_at_level(client, selected_level)
                community_id = request.args.get("community_id", "").strip()
                selected_community = next(
                    (
                        item
                        for item in communities
                        if item.get("community_id") == community_id
                    ),
                    None,
                )
                if selected_community:
                    entities = client.read_only_query(
                        "MATCH (entity:Entity)-[:IN_COMMUNITY]->"
                        "(:Community {community_id: $community_id}) "
                        "RETURN entity.entity_id AS entity_id, entity.name AS name, "
                        "entity.type AS type, entity.description AS description "
                        "ORDER BY entity.name LIMIT 150",
                        {"community_id": community_id},
                    )
                    entity_ids = [item["entity_id"] for item in entities]
                    relationships = (
                        client.read_only_query(
                            "MATCH (source:Entity)-[relationship:RELATED]->"
                            "(target:Entity) WHERE source.entity_id IN $entity_ids "
                            "AND target.entity_id IN $entity_ids "
                            "RETURN source.entity_id AS source_id, "
                            "target.entity_id AS target_id, "
                            "relationship.description AS description, "
                            "relationship.weight AS weight",
                            {"entity_ids": entity_ids},
                        )
                        if entity_ids
                        else []
                    )
                    graph_svg = _community_graph_svg(entities, relationships)

                entity_query = request.args.get("entity", "").strip()
                if entity_query:
                    entity_matches = client.read_only_query(
                        "MATCH (entity:Entity) WHERE entity.entity_id = $query "
                        "OR toLower(entity.name) CONTAINS toLower($query) "
                        "RETURN entity.entity_id AS entity_id, entity.name AS name, "
                        "entity.type AS type, entity.description AS description "
                        "ORDER BY entity.name LIMIT 20",
                        {"query": entity_query},
                    )
                    for match in entity_matches:
                        match["relationships"] = client.read_only_query(
                            "MATCH (center:Entity {entity_id: $entity_id})"
                            "-[relationship:RELATED]-(other:Entity) "
                            "RETURN other.entity_id AS entity_id, other.name AS name, "
                            "relationship.description AS description, "
                            "relationship.weight AS weight "
                            "ORDER BY relationship.weight DESC LIMIT 20",
                            {"entity_id": match["entity_id"]},
                        )
        except (Neo4jError, RuntimeError, ValueError, OSError) as error:
            messages.append(f"Không truy vấn được đồ thị Neo4j: {error}")
    if selected_community and selected_community.get("findings_json"):
        try:
            selected_community["findings"] = json.loads(
                selected_community["findings_json"]
            )
        except json.JSONDecodeError as error:
            messages.append(f"Báo cáo cộng đồng không hợp lệ: {error}")
    return render_template(
        "graph.html",
        stats=stats or {},
        levels=levels,
        selected_level=selected_level,
        communities=communities,
        selected_community=selected_community,
        entities=entities,
        relationships=relationships,
        entity_query=request.args.get("entity", ""),
        entity_matches=entity_matches,
        graph_svg=graph_svg,
        messages=messages,
    )


@main.get("/evaluation")
def evaluation_page():
    evaluation_dir = Path(current_app.config["EVALUATION_DIR"])
    summary, summary_error = _load_json(evaluation_dir / "summary.json")
    reference, reference_error = _load_json(
        Path(current_app.config["PAPER_REFERENCE_PATH"])
    )
    report_path = evaluation_dir / "report.md"
    report_html = ""
    report_error = None
    if report_path.is_file():
        try:
            report_html = markdown.markdown(
                html.escape(report_path.read_text(encoding="utf-8")),
                extensions=["tables"],
            )
        except OSError as error:
            report_error = str(error)
    messages = []
    if summary is None:
        messages.append(
            "Chưa có kết quả đánh giá."
            if not summary_error
            else f"Không đọc được kết quả đánh giá: {summary_error}"
        )
    if reference and reference.get("verified") is False:
        messages.append("Số liệu bài báo chưa được xác minh với PDF.")
    elif reference_error:
        messages.append(f"Không đọc được số liệu tham chiếu: {reference_error}")
    if not report_html:
        messages.append(
            "Chưa tạo báo cáo tổng hợp."
            if not report_error
            else f"Không đọc được báo cáo: {report_error}"
        )
    return render_template(
        "evaluation.html",
        summary=summary or {},
        reference=reference or {},
        report_html=report_html,
        messages=messages,
    )
