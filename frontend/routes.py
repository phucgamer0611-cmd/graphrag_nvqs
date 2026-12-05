"""Các trang dữ liệu, chunk và hỏi đáp."""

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
    eval_dir = Path(current_app.config["CHUNK_EVAL_DIR"])
    steps = []
    for label, path, command in (
        ("Tiền xử lý", processed_dir / "articles.jsonl", "python -m data.src.preprocess"),
        ("Chọn chunk size", eval_dir / "selection.json", "python -m data.src.eval_chunk_size"),
        ("Tạo chunk", processed_dir / "chunks.jsonl", "python -m data.src.build_chunks"),
    ):
        _, error = _load_jsonl(path) if path.suffix == ".jsonl" else _load_json(path)
        if error:
            state = "lỗi"
            guidance = f"Kiểm tra tệp kết quả: {error}"
        elif path.is_file():
            state = "xong"
            guidance = str(path)
        else:
            state = "chưa làm"
            guidance = f"Chạy lệnh: {command}"
        steps.append({"label": label, "state": state, "guidance": guidance})
    try:
        status = _service().status()
        neo4j = status.get("neo4j", "down")
        steps.append(
            {
                "label": "Neo4j",
                "state": "xong" if neo4j == "ok" else "lỗi",
                "guidance": "Đã kết nối." if neo4j == "ok" else "Kiểm tra cấu hình và dịch vụ Neo4j ở prompt tiếp theo.",
            }
        )
    except NotImplementedError:
        steps.append(
            {
                "label": "Neo4j",
                "state": "chưa làm",
                "guidance": "Backend Neo4j sẽ được cài đặt ở prompt tiếp theo.",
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
    articles, articles_error = _load_jsonl(processed_dir / "articles.jsonl")
    report_path = eda_dir / "eda_report.md"
    report_html = ""
    report_error = None
    if report_path.is_file():
        try:
            report_html = markdown.markdown(html.escape(report_path.read_text(encoding="utf-8")), extensions=["tables"])
        except OSError as error:
            report_error = str(error)
    search_number = request.args.get("dieu", "").strip().lower()
    if search_number:
        preview = [article for article in articles if str(article.get("dieu", "")).lower() == search_number]
        if not preview:
            search_message = f"Không tìm thấy Điều {search_number}."
        else:
            search_message = ""
    else:
        preview = articles[:20]
        search_message = ""
    messages = []
    if stats is None:
        messages.append(
            "Chưa có thống kê EDA. Chạy python -m data.src.eda."
            if not stats_error
            else f"Không đọc được eda_stats.json: {stats_error}"
        )
    if not report_html:
        messages.append(
            "Chưa có báo cáo EDA. Chạy python -m data.src.eda."
            if not report_error
            else f"Không đọc được báo cáo: {report_error}"
        )
    if not articles:
        messages.append(
            "Chưa có articles.jsonl. Chạy python -m data.src.preprocess."
            if not articles_error
            else f"Không đọc được dữ liệu Điều: {articles_error}"
        )
    return render_template(
        "data.html",
        stats=stats or {},
        report_html=report_html,
        articles=preview,
        messages=messages,
        search_number=search_number,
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
    except ValueError:
        selected_k = 4
    filtered_results = [row for row in results if row.get("k") == str(selected_k)]
    selected_article = request.args.get("dieu", "").strip().lower()
    chunks, chunks_error = _load_jsonl(processed_dir / "chunks.jsonl")
    article_chunks = [
        chunk for chunk in chunks if selected_article and str(chunk.get("dieu", "")).lower() == selected_article
    ]
    messages = []
    if not results:
        messages.append(
            "Chưa có kết quả đánh giá. Cần duyệt câu hỏi trong questions_suggested.csv, lưu vào questions.csv, "
            "rồi chạy python -m data.src.eval_chunk_size."
            if not results_error
            else f"Không đọc được results.csv: {results_error}"
        )
    if selection is None:
        messages.append(
            "Chưa có chunk size được chọn."
            if not selection_error
            else f"Không đọc được selection.json: {selection_error}"
        )
    if chunks_error:
        messages.append(f"Không đọc được chunks.jsonl: {chunks_error}")
    elif not chunks:
        messages.append("Chưa tạo chunks.jsonl. Chạy python -m data.src.build_chunks sau khi có chunk size.")
    if selected_article and chunks and not article_chunks:
        messages.append(f"Không tìm thấy chunk của Điều {selected_article}.")
    return render_template(
        "chunk_size.html",
        selection=selection or {},
        rows=filtered_results,
        selected_k=selected_k,
        selected_article=selected_article,
        article_chunks=article_chunks,
        messages=messages,
        chart_root="/chunk-size/figures",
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
                        executor.submit(service.answer, question, condition)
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
