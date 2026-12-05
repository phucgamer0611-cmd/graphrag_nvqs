"""Aggregate blind pairwise judgments after all agent batches are complete."""

import json
from pathlib import Path
from typing import Any

from scipy.stats import wilcoxon

import config
from evaluate.tools import CRITERIA

ROOT = Path(config.ROOT_DIR)
KEY_PATH = ROOT / "evaluate" / "work" / "key.json"
VERDICTS_PATH = ROOT / "evaluate" / "work" / "verdicts.jsonl"
ANSWERS_DIR = ROOT / "evaluate" / "answers"
OUTPUT_PATH = ROOT / "evaluate" / "results" / "summary.json"
REPORT_CRITERIA = (*CRITERIA, "grounding")
CONDITION_ORDER = {"c0": 0, "c1": 1, "c2": 2, "c3": 3, "ss": 4}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    ordered = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * len(p_values)
    previous = 0.0
    count = len(p_values)
    for rank, (index, p_value) in enumerate(ordered):
        candidate = min(1.0, (count - rank) * p_value)
        previous = max(previous, candidate)
        adjusted[index] = previous
    return adjusted


def _winner_condition(winner: str, entry: dict[str, Any]) -> str | None:
    if winner == "tie":
        return None
    return str(entry[f"condition_{winner.lower()}"])


def _pair_key(entry: dict[str, Any]) -> tuple[str, str]:
    conditions = [str(entry["condition_a"]), str(entry["condition_b"])]
    conditions.sort(key=lambda condition: (CONDITION_ORDER.get(condition, 99), condition))
    return conditions[0], conditions[1]


def _answer_costs(answers_dir: Path) -> dict[str, dict[str, float | int]]:
    manifest_path = answers_dir / "manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    costs = {}
    for condition in manifest.get("conditions", []):
        path = answers_dir / f"{condition}.jsonl"
        rows = [row for row in _read_jsonl(path) if not row.get("error")]
        if not rows:
            continue
        count = len(rows)
        costs[condition] = {
            "answer_count": count,
            "mean_context_tokens": sum(int(row["ctx_tokens"]) for row in rows) / count,
            "mean_model_calls": sum(int(row["llm_calls"]) for row in rows) / count,
            "mean_seconds": sum(float(row["seconds"]) for row in rows) / count,
            "total_context_tokens": sum(int(row["ctx_tokens"]) for row in rows),
            "total_model_calls": sum(int(row["llm_calls"]) for row in rows),
            "total_seconds": sum(float(row["seconds"]) for row in rows),
        }
    return costs


def aggregate_results(
    key: dict[str, Any],
    verdicts: list[dict[str, Any]],
    *,
    answers_dir: Path | None = None,
) -> dict[str, Any]:
    pending_ids = set(key)
    verdict_ids = {str(row["pair_id"]) for row in verdicts}
    if pending_ids != verdict_ids:
        missing = len(pending_ids - verdict_ids)
        extra = len(verdict_ids - pending_ids)
        raise ValueError(f"Judgments are incomplete: {missing} missing, {extra} unknown.")

    scores: dict[tuple[str, str, str], list[int]] = {}
    consistency: dict[str, dict[str, dict[str, str]]] = {}
    for verdict in verdicts:
        pair_id = str(verdict["pair_id"])
        entry = key[pair_id]
        comparison_id = str(entry["comparison_id"])
        swapped = bool(entry["is_swapped"])
        consistency.setdefault(comparison_id, {})[
            "swapped" if swapped else "original"
        ] = {}
        for criterion in REPORT_CRITERIA:
            winner = (
                verdict["criteria"][criterion]["winner"]
                if criterion in verdict.get("criteria", {})
                else verdict["grounding"]["winner"]
            )
            winner_condition = _winner_condition(winner, entry)
            consistency[comparison_id]["swapped" if swapped else "original"][
                criterion
            ] = "tie" if winner == "tie" else str(winner_condition)
            if swapped:
                continue
            first, second = _pair_key(entry)
            if winner == "tie":
                score = 50
            elif winner_condition == first:
                score = 100
            else:
                score = 0
            scores.setdefault((first, second, criterion), []).append(score)

    pairwise = []
    tests = []
    for (first, second, criterion), values in sorted(scores.items()):
        differences = [value - 50 for value in values]
        if not any(differences):
            p_value = 1.0
        else:
            p_value = float(
                wilcoxon(
                    differences,
                    zero_method="wilcox",
                    correction=False,
                    alternative="two-sided",
                    method="auto",
                ).pvalue
            )
        tests.append(
            {
                "condition_a": first,
                "condition_b": second,
                "criterion": criterion,
                "p_value": p_value,
            }
        )
        wins = values.count(100)
        losses = values.count(0)
        ties = values.count(50)
        pairwise.append(
            {
                "condition_a": first,
                "condition_b": second,
                "criterion": criterion,
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "count": len(values),
                "win_rate": sum(values) / (100 * len(values)),
                "wilcoxon_p": p_value,
            }
        )

    adjusted = holm_adjust([test["p_value"] for test in tests])
    for test, adjusted_p in zip(tests, adjusted):
        test["holm_adjusted_p"] = adjusted_p
        for row in pairwise:
            if all(
                row[field] == test[field]
                for field in ("condition_a", "condition_b", "criterion")
            ):
                row["holm_adjusted_p"] = adjusted_p
                break

    agreement: dict[str, dict[str, int]] = {}
    for comparison in consistency.values():
        if "original" not in comparison or "swapped" not in comparison:
            continue
        for criterion in REPORT_CRITERIA:
            counts = agreement.setdefault(criterion, {"consistent": 0, "total": 0})
            counts["total"] += 1
            counts["consistent"] += int(
                comparison["original"].get(criterion)
                == comparison["swapped"].get(criterion)
            )
    order_consistency = {
        criterion: {
            **counts,
            "rate": counts["consistent"] / counts["total"] if counts["total"] else None,
        }
        for criterion, counts in agreement.items()
    }

    return {
        "pairwise": pairwise,
        "statistical_tests": tests,
        "order_consistency": order_consistency,
        "answer_costs": _answer_costs(answers_dir or ANSWERS_DIR),
        "judged_pair_count": len(verdicts),
        "comparison_count": sum(not entry["is_swapped"] for entry in key.values()),
        "swapped_pair_count": sum(bool(entry["is_swapped"]) for entry in key.values()),
        "score_definition": {"win": 100, "loss": 0, "tie": 50},
    }


def main() -> None:
    key = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    verdicts = _read_jsonl(VERDICTS_PATH)
    summary = aggregate_results(key, verdicts)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT_PATH.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(OUTPUT_PATH)
    print(json.dumps({"summary": str(OUTPUT_PATH), "judged": len(verdicts)}, indent=2))


if __name__ == "__main__":
    main()
