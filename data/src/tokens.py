"""Token counting and text windows shared by preprocessing and chunking."""

from dataclasses import dataclass
from functools import lru_cache
import warnings

import config

CHARS_PER_TOKEN = 4.0


@dataclass(frozen=True)
class TokenWindow:
    start: int
    end: int
    n_tokens: int


@lru_cache(maxsize=1)
def _encoding():
    try:
        import tiktoken
    except ImportError:
        return None
    return tiktoken.get_encoding("cl100k_base")


def _token_boundaries(text: str) -> tuple[list[int], int]:
    encoding = _encoding()
    if encoding is None:
        warnings.warn(
            f"tiktoken is unavailable; estimating with {CHARS_PER_TOKEN} characters per token.",
            RuntimeWarning,
            stacklevel=2,
        )
        token_count = (len(text) + int(CHARS_PER_TOKEN) - 1) // int(CHARS_PER_TOKEN)
        boundaries = [min(index * int(CHARS_PER_TOKEN), len(text)) for index in range(token_count)]
        boundaries.append(len(text))
        return boundaries, token_count

    token_ids = encoding.encode(text, disallowed_special=())
    if not token_ids:
        return [0], 0
    utf8 = text.encode("utf-8")
    byte_offsets = [0]
    for token_id in token_ids:
        byte_offsets.append(byte_offsets[-1] + len(encoding.decode_single_token_bytes(token_id)))
    if byte_offsets[-1] != len(utf8):
        raise ValueError("Tokenizer byte spans do not match the source text.")
    boundaries = [
        len(utf8[:offset].decode("utf-8", errors="ignore"))
        for offset in byte_offsets
    ]
    return boundaries, len(token_ids)


def count_tokens(text: str) -> int:
    encoding = _encoding()
    if encoding is None:
        _token_boundaries(text)
        return (len(text) + int(CHARS_PER_TOKEN) - 1) // int(CHARS_PER_TOKEN)
    return len(encoding.encode(text, disallowed_special=()))


def split_by_tokens(
    text: str,
    max_tokens: int,
    overlap_tokens: int = 0,
) -> list[TokenWindow]:
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive.")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < max_tokens.")
    boundaries, token_count = _token_boundaries(text)
    if token_count == 0:
        return []

    windows = []
    start_token = 0
    while start_token < token_count:
        end_token = min(token_count, start_token + max_tokens)
        start = boundaries[start_token]
        end = boundaries[end_token]
        if end <= start:
            end_token = min(token_count, start_token + 1)
            end = boundaries[end_token]
        while end_token > start_token + 1 and count_tokens(text[start:end]) > max_tokens:
            end_token -= 1
            end = boundaries[end_token]
        window_tokens = count_tokens(text[start:end])
        windows.append(TokenWindow(start, end, window_tokens))
        if end_token == token_count:
            break
        start_token = max(start_token + 1, end_token - overlap_tokens)
    return windows


def fallback_tokenizer_active() -> bool:
    return _encoding() is None
