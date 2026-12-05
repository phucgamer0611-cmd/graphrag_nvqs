"""Podcast data, chunk evaluation and question-answering routes."""

import csv
import html
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import markdown
from flask import Blueprint, current_app, jsonify, render_template, request, send_from_directory

from backend.service import CONDITIONS, get_service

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
                with ThreadPoolExecutor(max_workers=len(conditions) or 1) as executor:
                    futures = [
                        executor.submit(service.answer, condition, question)
                        for condition in conditions
                    ]
                    answers = [future.result() for future in futures]
            except NotImplementedError:
                notice = "Dịch vụ hỏi đáp thật chưa được cài đặt. Bật USE_FAKE_SERVICE=1 để xem dữ liệu minh họa."
    return render_template(
        "ask.html",
        question=question,
        answers=answers,
        conditions=CONDITIONS,
        notice=notice,
    )


@main.get("/healthz")
def healthz():
    try:
        status = _service().status()
    except NotImplementedError:
        status = {"neo4j": "not_implemented", "ollama": "not_implemented", "index": "missing"}
    return jsonify({"status": "ok", **status})
