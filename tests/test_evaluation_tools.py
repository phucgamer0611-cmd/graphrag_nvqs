import json

import pytest

from evaluate.tools import next_pending, record_verdict, validate_verdict


def _verdict():
    return {
        "aspects": ["Coverage across technologies", "Recurring trade-offs"],
        "verification": {
            side: [
                {
                    "claim": f"Claim {index}",
                    "status": "supported",
                    "evidence": "ep_001_0001",
                }
                for index in range(3)
            ]
            for side in ("A", "B")
        },
        "criteria": {
            criterion: {"winner": "tie", "reason": "Both answers cover the aspect."}
            for criterion in (
                "comprehensiveness",
                "diversity",
                "empowerment",
                "directness",
            )
        },
        "grounding": {"winner": "A", "reason": "More claims have source support."},
    }


def test_verdict_schema_requires_three_to_five_verified_claims_per_answer():
    verdict = _verdict()
    assert validate_verdict(verdict)["grounding"]["winner"] == "A"
    verdict["verification"]["A"] = verdict["verification"]["A"][:2]
    with pytest.raises(ValueError, match="3 to 5"):
        validate_verdict(verdict)


def test_record_verdict_removes_a_pair_from_the_pending_queue(tmp_path):
    pending_path = tmp_path / "pending.jsonl"
    verdicts_path = tmp_path / "verdicts.jsonl"
    pending_path.write_text(
        json.dumps({"pair_id": "pair_0001", "question": "Question", "answer_a": "A", "answer_b": "B"}) + "\n",
        encoding="utf-8",
    )

    record_verdict(
        "pair_0001",
        _verdict(),
        pending_path=pending_path,
        verdicts_path=verdicts_path,
    )

    assert next_pending(5, pending_path, verdicts_path) == []
    with pytest.raises(ValueError, match="already has a verdict"):
        record_verdict(
            "pair_0001",
            _verdict(),
            pending_path=pending_path,
            verdicts_path=verdicts_path,
        )
