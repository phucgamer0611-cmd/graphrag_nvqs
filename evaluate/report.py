"""Render the final Vietnamese report from measured local evaluation outputs."""

import json
from pathlib import Path
from typing import Any

import config

ROOT = Path(config.ROOT_DIR)
RESULTS_DIR = ROOT / "evaluate" / "results"


def _number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "chưa có"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(
    summary: dict[str, Any],
    graph_stats: dict[str, Any],
    reference: dict[str, Any],
    comparison: dict[str, Any],
    calibration: dict[str, Any] | None = None,
) -> str:
    conditions = list(summary.get("answer_costs", {}))
    lines = [
        "# Báo cáo đánh giá GraphRAG podcast",
        "",
        "> Số liệu bài báo chưa được xác minh với PDF. Kết quả của nhóm chỉ mô tả chiều hướng và chi phí tương đối.",
        "",
        "## Thiết lập",
        "",
        "| Thành phần | Thiết lập |",
        "|---|---|",
        f"| Dữ liệu | Podcast, {graph_stats.get('nodes', {}).get('Document', 'chưa có')} tập, "
        f"{graph_stats.get('input_chunk_count', 'chưa có')} chunk paper600 |",
        f"| Mô hình sinh | `{config.GENERATION_MODEL}` |",
        f"| Mô hình embedding | `{config.EMBEDDING_MODEL}` |",
        f"| Điều kiện có câu trả lời | {', '.join(conditions) if conditions else 'chưa có'} |",
        f"| Số câu hỏi | {summary.get('question_count', 'chưa có')} |",
        "| Câu hỏi | 30 câu sensemaking; bộ câu hỏi chưa được người duyệt |",
        "| Báo cáo cộng đồng | Chấp nhận 1 đến 5 findings; tối đa hai lần sửa định dạng |",
        "| Giám khảo | Agent Copilot trong cùng phiên với người dựng hệ thống |",
        "",
        "Việc làm mù dựa trên quy ước: nội dung chấm chỉ lộ cặp A/B qua `pending.jsonl` và công cụ; giám khảo và người dựng hệ thống cùng một phiên agent.",
        "",
        "## Thống kê đồ thị tương đương Bảng 2",
        "",
        "| Cấp | Cộng đồng | Token báo cáo | Tỉ lệ so với TS | low_quality |",
        "|---|---:|---:|---:|---:|",
    ]
    for level, row in sorted(
        graph_stats.get("communities_by_paper_level", {}).items(),
        key=lambda item: int(item[0]),
    ):
        lines.append(
            f"| C{level} | {row.get('community_count', 0)} | "
            f"{row.get('report_tokens', 0)} | "
            f"{_number(float(row.get('ratio_of_chunk_tokens', 0)) * 100)}% | "
            f"{row.get('low_quality_count', 0)} |"
        )
    lines.extend(
        [
            "",
            f"Nút: {graph_stats.get('node_count', 'chưa có')}; cạnh: {graph_stats.get('edge_count', 'chưa có')}; "
            f"cạnh CHILD_OF: {graph_stats.get('child_of_count', 'chưa có')}; thực thể cô lập: "
            f"{graph_stats.get('isolated_entity_count', 'chưa có')}; thành phần liên thông: "
            f"{graph_stats.get('connected_component_count', 'chưa có')}; báo cáo low_quality: "
            f"{graph_stats.get('low_quality_report_count', 'chưa có')}.",
            "",
            f"Chunk extraction low_quality: "
            f"{graph_stats.get('steps', {}).get('extract', {}).get('low_quality_chunks', 'chưa có')}; "
            f"quan hệ bị bỏ: "
            f"{graph_stats.get('steps', {}).get('extract', {}).get('skipped_relationship_count', 'chưa có')}.",
            "",
            f"Tổng lượt gọi LLM lập chỉ mục: {graph_stats.get('llm_calls', 'chưa có')}; thời gian lập chỉ mục: "
            f"{_number(graph_stats.get('elapsed_seconds'))} giây.",
            "",
            "## Chi phí trả lời",
            "",
            "| Điều kiện | Số câu trả lời | Token ngữ cảnh trung bình | Lượt gọi mô hình trung bình | Thời gian trung bình (giây) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for condition, row in summary.get("answer_costs", {}).items():
        lines.append(
            f"| {condition} | {row.get('answer_count', 0)} | "
            f"{_number(row.get('mean_context_tokens'))} | "
            f"{_number(row.get('mean_model_calls'))} | "
            f"{_number(row.get('mean_seconds'))} |"
        )
    lines.extend(
        [
            "",
            "## Kết quả so sánh cặp",
            "",
            "| Cặp | Tiêu chí | Thắng | Thua | Hòa | Tỉ lệ thắng | Wilcoxon p | Holm p |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary.get("pairwise", []):
        lines.append(
            f"| {row['condition_a']} so với {row['condition_b']} | {row['criterion']} | "
            f"{row['wins']} | {row['losses']} | {row['ties']} | "
            f"{_number(float(row['win_rate']) * 100, 1)}% | "
            f"{_number(row.get('wilcoxon_p'), 4)} | "
            f"{_number(row.get('holm_adjusted_p'), 4)} |"
        )
    lines.extend(
        [
            "",
            f"Số cặp đã chấm: {summary.get('judged_pair_count', 0)}; trong đó "
            f"{summary.get('swapped_pair_count', 0)} cặp hoán đổi được dùng để đo nhất quán.",
            "",
            "### Độ nhất quán cặp hoán đổi",
            "",
            "| Tiêu chí | Nhất quán | Tổng cặp | Tỉ lệ |",
            "|---|---:|---:|---:|",
        ]
    )
    for criterion, row in summary.get("order_consistency", {}).items():
        rate = row.get("rate")
        lines.append(
            f"| {criterion} | {row.get('consistent', 0)} | {row.get('total', 0)} | "
            f"{_number(float(rate) * 100, 1) if rate is not None else 'chưa có'}% |"
        )
    lines.extend(
        [
            "",
            "## Đối chiếu bài báo",
            "",
            "**Cảnh báo:** `paper_reference.json` giữ `verified=false`; cần đối chiếu PDF trước khi trích dẫn.",
            "",
            "| Cặp | Tiêu chí | Tỉ lệ thắng của nhóm | Khoảng podcast trong bài |",
            "|---|---|---:|---:|",
        ]
    )
    for row in comparison.get("comparisons", []):
        paper_range = row.get("paper_range")
        range_text = (
            f"{paper_range['min']} đến {paper_range['max']}%"
            if isinstance(paper_range, dict)
            else "không có"
        )
        lines.append(
            f"| {row['condition_a']} so với {row['condition_b']} | {row['criterion']} | "
            f"{_number(float(row['win_rate']) * 100, 1)}% | {range_text} |"
        )
    paper_table = reference.get("table_2", {})
    if paper_table:
        lines.extend(
            [
                "",
                "Số liệu Bảng 2 được cung cấp để đối chiếu, chưa xác minh:",
                "",
                "| Bộ dữ liệu | Cấp | Cộng đồng | Token | Tỉ lệ TS |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for dataset in ("podcast", "news"):
            for level, row in paper_table.get(dataset, {}).items():
                lines.append(
                    f"| {dataset} | {level} | {row['communities']} | "
                    f"{row['tokens']} | {row['ratio']}% |"
                )
    lines.extend(
        [
            "",
            "Bài báo dùng bộ dữ liệu và quy mô khác, giám khảo khác, cùng 125 câu mỗi tập; nhóm dùng năm tập, 30 câu và qwen2.5:3b. Đây là khác biệt thiết lập, không phải kết quả đo tương đương.",
            "",
            "## Hiệu chuẩn người",
            "",
        ]
    )
    if calibration:
        lines.append(
            f"Đã rút {calibration.get('sample_count', 0)} cặp để người dùng chấm tay. "
            "Chưa có đánh giá người; kappa chưa được tính."
        )
    else:
        lines.append("Chưa có mẫu hiệu chuẩn.")
    lines.extend(
        [
            "",
            "## Diễn giải",
            "",
            "Các tỉ lệ thắng, chi phí token, lượt gọi, thời gian và thống kê đồ thị ở trên là số đo từ lần chạy này. Khác biệt về quy mô dữ liệu, số câu hỏi, mô hình sinh và giám khảo có thể ảnh hưởng kết quả; đây là suy luận, không phải kết quả đo.",
            "",
            "## Việc cần làm thủ công",
            "",
            "- Duyệt bộ 30 câu sensemaking.",
            "- Xác minh số liệu bài báo với PDF và điền các ô Hình 2.",
            "- Chấm 15 cặp mẫu hiệu chuẩn bằng người.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    summary_path = RESULTS_DIR / "summary.json"
    graph_path = RESULTS_DIR / "graph_stats.json"
    reference_path = ROOT / "evaluate" / "paper_reference.json"
    comparison_path = RESULTS_DIR / "paper_comparison.json"
    calibration_path = RESULTS_DIR / "human_calibration_status.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    graph_stats = json.loads(graph_path.read_text(encoding="utf-8"))
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    calibration = (
        json.loads(calibration_path.read_text(encoding="utf-8"))
        if calibration_path.is_file()
        else None
    )
    questions_path = ROOT / "evaluate" / "questions" / "sensemaking_30.jsonl"
    if questions_path.is_file():
        with questions_path.open(encoding="utf-8") as file:
            summary["question_count"] = sum(bool(line.strip()) for line in file)
    report_path = RESULTS_DIR / "report.md"
    report_path.write_text(
        render_report(summary, graph_stats, reference, comparison, calibration),
        encoding="utf-8",
    )
    print(json.dumps({"report": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
