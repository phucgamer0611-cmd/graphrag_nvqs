"""Cấu hình đường dẫn và mô hình của dự án."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")


def _project_path(variable: str, default: str) -> Path:
    value = Path(os.getenv(variable, default)).expanduser()
    return value if value.is_absolute() else ROOT_DIR / value


RAW_PDF = _project_path("RAW_PDF", "data/raw/nvqs.pdf")
PROCESSED_DIR = _project_path("PROCESSED_DIR", "data/processed")
EDA_DIR = _project_path("EDA_DIR", "data/eda")
CHUNK_EVAL_DIR = _project_path("CHUNK_EVAL_DIR", "data/chunk_eval")
VECTOR_CACHE_DIR = _project_path("VECTOR_CACHE_DIR", "data/processed/vector_cache")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "qwen2.5:3b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
CHARS_PER_TOKEN = float(os.getenv("CHARS_PER_TOKEN", "2.3"))
USE_FAKE_SERVICE = os.getenv("USE_FAKE_SERVICE", "0") == "1"
