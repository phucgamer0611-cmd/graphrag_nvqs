import pytest

from data.src.chunking import chunk_document


def test_chunk_document_preserves_text_spans_and_overlap():
    text = (
        "Host: The first topic has enough detail for a complete sentence. "
        "Guest: The second topic continues the discussion with another sentence. "
    ) * 8
    document = {"doc_id": "ep_001", "title": "Sample", "text": text}

    chunks = chunk_document(document, size_tokens=16, overlap_tokens=3)

    assert len(chunks) > 1
    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(text)
    assert all(chunk.text == text[chunk.char_start:chunk.char_end] for chunk in chunks)
    assert all(chunk.char_end > chunk.char_start for chunk in chunks)
    assert all(chunk.n_tokens <= 18 for chunk in chunks)
    assert all(left.char_end > right.char_start for left, right in zip(chunks, chunks[1:]))
    assert [chunk.chunk_id for chunk in chunks] == [
        f"ep_001_{index:04d}" for index in range(1, len(chunks) + 1)
    ]


def test_chunk_document_validates_sizes_and_document_fields():
    with pytest.raises(ValueError, match="size_tokens"):
        chunk_document({"doc_id": "ep", "text": "words"}, 0, 0)
    with pytest.raises(ValueError, match="overlap_tokens"):
        chunk_document({"doc_id": "ep", "text": "words"}, 10, 10)
    with pytest.raises(ValueError, match="doc_id"):
        chunk_document({"text": "words"}, 10, 0)
