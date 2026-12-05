"""Cấu hình đường dẫn và mô hình của dự án."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")


def _project_path(variable: str, default: str) -> Path:
    value = Path(os.getenv(variable, default)).expanduser()
    return value if value.is_absolute() else ROOT_DIR / value


RAW_DATA_DIR = _project_path("RAW_DATA_DIR", "data/raw/podcast")
PROCESSED_DIR = _project_path("PROCESSED_DIR", "data/processed")
EDA_DIR = _project_path("EDA_DIR", "data/eda")
CHUNK_EVAL_DIR = _project_path("CHUNK_EVAL_DIR", "data/chunk_eval")
VECTOR_CACHE_DIR = _project_path("VECTOR_CACHE_DIR", "data/processed/vector_cache")
DEFAULT_EPISODES = int(os.getenv("DEFAULT_EPISODES", "5"))
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "300"))
DATA_SEED = int(os.getenv("DATA_SEED", "42"))

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "qwen2.5:3b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
CHARS_PER_TOKEN = float(os.getenv("CHARS_PER_TOKEN", "4.0"))
USE_FAKE_SERVICE = os.getenv("USE_FAKE_SERVICE", "0") == "1"
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")
NEO4J_READ_TIMEOUT = float(os.getenv("NEO4J_READ_TIMEOUT", "15"))
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))
GRAPH_CHUNKS = os.getenv("GRAPH_CHUNKS", "paper600").strip().lower()
GLEANING = int(os.getenv("GLEANING", "1"))
MAX_COMMUNITY_SIZE = int(os.getenv("MAX_COMMUNITY_SIZE", "10"))
MAX_COMMUNITY_LEVEL = int(os.getenv("MAX_COMMUNITY_LEVEL", "4"))
CTX_TOKENS = int(os.getenv("CTX_TOKENS", "8192"))
ASK_TIMEOUT_SECONDS = int(os.getenv("ASK_TIMEOUT_SECONDS", "900"))
ENABLE_TS = os.getenv("ENABLE_TS", "0") == "1"
GRAPH_CACHE_DIR = _project_path("GRAPH_CACHE_DIR", "data/processed/graph_cache")
