"""Draw a blind human-calibration sample without entering human judgments."""

import json
import random
from pathlib import Path
from typing import Any

import config

ROOT = Path(config.ROOT_DIR)
PENDING_PATH = ROOT / "evaluate" / "work" / "pending.jsonl"
SAMPLE_PATH = ROOT / "evaluate" / "results" / "human_calibration_sample.jsonl"
STATUS_PATH = ROOT / "evaluate" / "results" / "human_calibration_status.json"
SAMPLE_SIZE = 15
SEED = 42


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def draw_sample(
    pending_path: Path = PENDING_PATH,
    sample_path: Path = SAMPLE_PATH,
    status_path: Path = STATUS_PATH,
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    pending = _read_jsonl(pending_path)
    if len(pending) < SAMPLE_SIZE:
        raise ValueError(f"Need at least {SAMPLE_SIZE} pending pairs.")
    sample = random.Random(seed).sample(pending, SAMPLE_SIZE)
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path.write_text(
        "".join(
            json.dumps(
                {
                    **row,
                    "human_review_status": "awaiting_human",
                    "human_verdict": None,
                },
                ensure_ascii=False,
            )
            + "\n"
            for row in sample
        ),
        encoding="utf-8",
    )
    status = {
        "sample_count": SAMPLE_SIZE,
        "human_reviews_completed": 0,
        "status": "awaiting_human_review",
        "kappa": "not_calculated",
    }
    status_path.write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return status


def main() -> None:
    result = draw_sample()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
