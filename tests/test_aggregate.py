from evaluate.aggregate import aggregate_results, holm_adjust
from evaluate.report import render_report


def _verdict(pair_id, winners):
    return {
        "pair_id": pair_id,
        "criteria": {
            criterion: {"winner": winner, "reason": "Evidence and coverage."}
            for criterion, winner in winners.items()
            if criterion != "grounding"
        },
        "grounding": {
            "winner": winners["grounding"],
            "reason": "Source support was compared.",
        },
    }


def test_aggregate_maps_blind_winners_to_100_0_50_and_checks_swaps():
    key = {
        "pair_1": {
            "comparison_id": "comparison_1",
            "is_swapped": False,
            "condition_a": "c0",
            "condition_b": "ss",
        },
        "pair_2": {
            "comparison_id": "comparison_1",
            "is_swapped": True,
            "condition_a": "ss",
            "condition_b": "c0",
        },
        "pair_3": {
            "comparison_id": "comparison_2",
            "is_swapped": False,
            "condition_a": "ss",
            "condition_b": "c0",
        },
    }
    winners = {
        "comprehensiveness": "A",
        "diversity": "tie",
        "empowerment": "B",
        "directness": "A",
        "grounding": "A",
    }
    swapped_winners = {
        "comprehensiveness": "B",
        "diversity": "tie",
        "empowerment": "A",
        "directness": "B",
        "grounding": "B",
    }
    verdicts = [
        _verdict("pair_1", winners),
        _verdict("pair_2", swapped_winners),
        _verdict(
            "pair_3",
            {
                "comprehensiveness": "tie",
                "diversity": "B",
                "empowerment": "A",
                "directness": "tie",
                "grounding": "B",
            },
        ),
    ]

    summary = aggregate_results(key, verdicts)

    comp = next(
        row
        for row in summary["pairwise"]
        if row["criterion"] == "comprehensiveness"
    )
    assert (comp["wins"], comp["losses"], comp["ties"]) == (1, 0, 1)
    assert comp["win_rate"] == 0.75
    assert summary["order_consistency"]["comprehensiveness"]["rate"] == 1
    assert summary["comparison_count"] == 2
    assert summary["swapped_pair_count"] == 1
    assert comp["wilcoxon_p"] == 1
    assert 0 <= comp["holm_adjusted_p"] <= 1


def test_holm_adjustment_preserves_original_order_and_monotonicity():
    adjusted = holm_adjust([0.04, 0.01, 0.03])
    assert adjusted == [0.06, 0.03, 0.06]


def test_report_marks_reference_unverified_and_human_kappa_pending():
    report = render_report(
        {"answer_costs": {}, "pairwise": []},
        {"input_chunk_count": 3, "communities_by_paper_level": {}},
        {
            "verified": False,
            "table_2": {
                "podcast": {
                    "C0": {"communities": 34, "tokens": 100, "ratio": 2.6}
                }
            },
        },
        {"comparisons": []},
        {"sample_count": 15},
    )

    assert "chưa được xác minh với PDF" in report
    assert "Chưa có đánh giá người" in report
    assert "| podcast | C0 | 34 | 100 | 2.6% |" in report
