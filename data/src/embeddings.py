"""Tạo embedding bằng Ollama và lưu cache cục bộ theo nội dung."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import ollama
import httpx

import config

BATCH_SIZE = 32


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class OllamaEmbedder:
    def __init__(
        self,
        model: str = config.EMBEDDING_MODEL,
        cache_dir: Path = config.VECTOR_CACHE_DIR,
        host: str = config.OLLAMA_HOST,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.cache_dir = cache_dir
        self.client = client or ollama.Client(host=host)
        self.calls = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model_cache_dir = self.cache_dir / content_hash(self.model)[:12]
        model_cache_dir.mkdir(parents=True, exist_ok=True)
        vectors: list[list[float] | None] = [None] * len(texts)
        missing: dict[str, str] = {}
        for index, text in enumerate(texts):
            key = content_hash(text)
            cache_path = model_cache_dir / f"{key}.json"
            if cache_path.is_file():
                vectors[index] = json.loads(cache_path.read_text(encoding="utf-8"))
            else:
                missing.setdefault(key, text)

        if missing:
            missing_items = list(missing.items())
            for offset in range(0, len(missing_items), BATCH_SIZE):
                batch = missing_items[offset : offset + BATCH_SIZE]
                try:
                    self.calls += 1
                    response = self.client.embed(
                        model=self.model,
                        input=[text for _, text in batch],
                    )
                except (ollama.ResponseError, httpx.HTTPError) as error:
                    raise RuntimeError(
                        f"Không thể tạo embedding bằng Ollama ({self.model}) tại {config.OLLAMA_HOST}: {error}"
                    ) from error
                returned_vectors = response.embeddings
                if len(returned_vectors) != len(batch):
                    raise RuntimeError("Ollama trả về số vector không khớp số văn bản yêu cầu.")
                for (key, _), vector in zip(batch, returned_vectors):
                    if len(vector) == 0:
                        raise RuntimeError(f"Ollama trả vector rỗng cho nội dung hash {key}.")
                    as_list = [float(value) for value in vector]
                    (model_cache_dir / f"{key}.json").write_text(
                        json.dumps(as_list), encoding="utf-8"
                    )
                    for index, original in enumerate(texts):
                        if content_hash(original) == key:
                            vectors[index] = as_list

        dimensions = {len(vector) for vector in vectors if vector is not None}
        if len(dimensions) != 1 or any(vector is None for vector in vectors):
            raise RuntimeError("Cache embedding chứa kích thước vector không nhất quán.")
        return np.asarray(vectors, dtype=np.float32)


def cosine_similarity_matrix(query_vectors: np.ndarray, document_vectors: np.ndarray) -> np.ndarray:
    if query_vectors.ndim != 2 or document_vectors.ndim != 2:
        raise ValueError("Embedding phải là ma trận hai chiều.")
    if query_vectors.shape[1] != document_vectors.shape[1]:
        raise ValueError("Số chiều embedding truy vấn và tài liệu không khớp.")
    query_norms = np.linalg.norm(query_vectors, axis=1, keepdims=True)
    document_norms = np.linalg.norm(document_vectors, axis=1, keepdims=True).T
    denominator = query_norms * document_norms
    return np.divide(
        query_vectors @ document_vectors.T,
        denominator,
        out=np.zeros((query_vectors.shape[0], document_vectors.shape[0]), dtype=np.float32),
        where=denominator != 0,
    )
