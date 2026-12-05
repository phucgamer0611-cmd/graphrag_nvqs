from evaluate.generate_questions import review_question


def test_auto_review_rejects_context_dependent_single_event_and_duplicates():
    assert review_question(
        "How do recurring themes connect the guests' approaches to technology across the collection?",
        [],
    )[0]
    valid, reasons = review_question(
        "What recurring themes connect the guests' approaches to technology in this episode?",
        [],
    )
    assert not valid
    assert "episode_or_transcript_reference" in reasons
    valid, reasons = review_question("When did the guest launch the product?", [])
    assert not valid
    assert "single_event_lookup" in reasons
    valid, reasons = review_question(
        "How do recurring themes connect the guests' approaches to technology across the collection?",
        ["How do recurring themes connect the guests' approaches to technology across the collection?"],
    )
    assert not valid
    assert "duplicate_or_near_duplicate" in reasons
