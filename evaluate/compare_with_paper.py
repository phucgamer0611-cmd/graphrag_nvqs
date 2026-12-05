"""Compare measured pairwise rates with the unverified paper ranges."""

import json
from pathlib import Path
from typing import Any

import config

ROOT = Path(config.ROOT_DIR)
SUMMARY_PATH = ROOT / "evaluate" / "results" / "summary.json"
REFERENCE_PATH = ROOT / "evaluate" / "paper_reference.json"
OUTPUT_PATH = ROOT / "evaluate" / "results" / "paper_comparison.json"
PAPER_METRICS = ("comprehensiveness", "diversity")


def compare_with_paper(
    summary: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    comparisons = []
    for row in summary.get("pairwise", []):
        if row.get("condition_b") != "ss" or row.get("criterion") not in PAPER_METRICS:
            continue
        range_data = (
            reference.get("win_rate_ranges", {})
            .get("podcast", {})
            .get(row["criterion"])
        )
        comparisons.append(
            {
                **row,
                "paper_range": range_data,
                "paper_verified": bool(reference.get("verified", False)),
            }
        )
    return {
        "dataset": "podcast",
        "paper_verified": bool(reference.get("verified", False)),
        "comparisons": comparisons,
        "note": (
            "Measured rates are compared by direction and relative range only; "
            "the paper reference remains unverified against the PDF."
        ),
    }


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    result = compare_with_paper(summary, reference)
    temporary = OUTPUT_PATH.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(OUTPUT_PATH)
    print(json.dumps({"comparison": str(OUTPUT_PATH)}, indent=2))


if __name__ == "__main__":
    main()
