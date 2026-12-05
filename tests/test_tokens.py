import pytest

from data.src.tokens import count_tokens, split_by_tokens


def test_token_count_and_windows_preserve_unicode_text_with_overlap():
    text = "José joined the team. 你好，世界。 " * 8
    windows = split_by_tokens(text, max_tokens=8, overlap_tokens=2)

    assert count_tokens(text) > 8
    assert len(windows) > 1
    assert windows[0].start == 0
    assert windows[-1].end == len(text)
    assert all(window.start < window.end for window in windows)
    assert all(window.n_tokens <= 8 for window in windows)
    assert all(left.end > right.start for left, right in zip(windows, windows[1:]))
    covered = [False] * len(text)
    for window in windows:
        assert count_tokens(text[window.start:window.end]) <= 8
        covered[window.start:window.end] = [True] * (window.end - window.start)
    assert all(covered)


@pytest.mark.parametrize(
    ("max_tokens", "overlap_tokens"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_split_by_tokens_rejects_invalid_limits(max_tokens, overlap_tokens):
    with pytest.raises(ValueError):
        split_by_tokens("text", max_tokens, overlap_tokens)
