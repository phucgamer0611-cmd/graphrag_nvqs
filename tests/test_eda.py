import pytest

from data.src.eda import calculate_stats, render_report


def test_eda_reports_measured_episode_lengths_words_tokens_and_turns():
    documents = [
        {
            "doc_id": "ep_001",
            "title": "Sample",
            "text": "Host: Artificial intelligence changes research.\nGuest: It changes collaboration.",
        }
    ]

    stats = calculate_stats(documents)

    assert stats["document_count"] == 1
    assert stats["total_chars"] == len(documents[0]["text"])
    assert stats["total_words"] == 9
    assert stats["speaker_turns"] == 2
    assert stats["episodes"][0]["n_tokens"] > 0
    assert "| Episodes | 1 |" in render_report(stats)
    assert "artificial" in {item["term"] for item in stats["top_terms"]}


def test_eda_rejects_empty_documents():
    with pytest.raises(ValueError, match="No podcast documents"):
        calculate_stats([])
