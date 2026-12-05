"""Production Service implementation for local podcast GraphRAG."""

import time
from typing import Any, Callable

from neo4j.exceptions import Neo4jError

import config
from backend.graph.neo4j_client import Neo4jClient
from backend.search.conditions import (
    community_answer,
    normal_answer,
    ss_answer,
    ts_answer,
)
from backend.llm.prompts import final_answer_messages
from backend.service import Answer
from backend.llm.ollama_client import OllamaClient
from data.src.embeddings import OllamaEmbedder
from data.src.tokens import count_tokens

ANSWER_OUTPUT_TOKENS = 2048
ANSWER_PROMPT_RESERVE = 128


class GraphRAGService:
    def __init__(
        self,
        *,
        client: Any | None = None,
        embedder: Any | None = None,
        llm_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.client = client or Neo4jClient()
        self.embedder = embedder or OllamaEmbedder()
        self.llm_factory = llm_factory or OllamaClient

    def available_conditions(self) -> list[str]:
        conditions = ["normal"]
        try:
            chunks = self.client.read_only_query(
                "MATCH (chunk:Chunk) RETURN count(chunk) AS count"
            )
            chunk_count = int(chunks[0]["count"]) if chunks else 0
            if not chunk_count:
                return conditions

            indexes = self.client.read_only_query(
                "SHOW VECTOR INDEXES YIELD name, state "
                "WHERE name = 'chunk_embedding_index' RETURN state"
            )
            if indexes and indexes[0].get("state") == "ONLINE":
                conditions.append("ss")

            levels = self.client.read_only_query(
                "MATCH (community:Community) "
                "RETURN DISTINCT community.paper_level AS paper_level "
                "ORDER BY paper_level"
            )
            present_levels = {int(row["paper_level"]) for row in levels}
            for level in range(4):
                if level in present_levels:
                    conditions.append(f"c{level}")
            if config.ENABLE_TS:
                conditions.append("ts")
        except Neo4jError as error:
            print(f"Neo4j conditions unavailable: {error}")
        return conditions

    def answer(self, condition: str, question: str) -> Answer:
        started = time.perf_counter()
        if not question.strip():
            return Answer(
                condition=condition,
                question=question,
                text="",
                ctx_tokens=0,
                llm_calls=0,
                seconds=0,
                error="Question cannot be empty.",
            )
        context_budget = (
            config.CTX_TOKENS
            - ANSWER_OUTPUT_TOKENS
            - ANSWER_PROMPT_RESERVE
            - count_tokens(
                "\n".join(
                    message["content"]
                    for message in final_answer_messages(question, "")
                )
            )
        )
        if context_budget < 1:
            return Answer(
                condition=condition,
                question=question,
                text="",
                ctx_tokens=0,
                llm_calls=0,
                seconds=time.perf_counter() - started,
                context=[],
                error="Question is too long for the configured model context window.",
            )
        if condition != "normal" and condition not in self.available_conditions():
            return Answer(
                condition=condition,
                question=question,
                text="",
                ctx_tokens=0,
                llm_calls=0,
                seconds=time.perf_counter() - started,
                context=[],
                error=f"Condition {condition!r} is not available.",
            )
        llm = self.llm_factory()
        calls_before = int(getattr(llm, "calls", 0))
        try:
            if condition == "normal":
                result = normal_answer(question, llm)
            elif condition == "ss":
                result = ss_answer(
                    question,
                    self.client,
                    self.embedder,
                    llm,
                    context_budget=context_budget,
                )
            elif condition in {"c0", "c1", "c2", "c3"}:
                result = community_answer(
                    condition,
                    question,
                    self.client,
                    llm,
                    context_budget=context_budget,
                    seed=config.DATA_SEED,
                )
            elif condition == "ts" and config.ENABLE_TS:
                result = ts_answer(
                    question,
                    self.client,
                    llm,
                    context_budget=context_budget,
                    seed=config.DATA_SEED,
                )
            else:
                raise ValueError(f"Condition {condition!r} is not available.")
        except (Neo4jError, RuntimeError, ValueError, OSError) as error:
            return Answer(
                condition=condition,
                question=question,
                text="",
                ctx_tokens=0,
                llm_calls=int(getattr(llm, "calls", 0)) - calls_before,
                seconds=time.perf_counter() - started,
                context=[],
                error=str(error),
            )
        result.seconds = time.perf_counter() - started
        return result

    def status(self) -> dict[str, Any]:
        status: dict[str, Any] = {
            "neo4j": "down",
            "ollama": "down",
            "index": "missing",
        }
        try:
            self.client.verify_connectivity()
            status["neo4j"] = "ok"
            chunk_rows = self.client.read_only_query(
                "MATCH (chunk:Chunk) RETURN count(chunk) AS count"
            )
            community_rows = self.client.read_only_query(
                "MATCH (community:Community) RETURN count(community) AS count"
            )
            status["index"] = (
                "ready"
                if chunk_rows and int(chunk_rows[0]["count"]) > 0
                else "missing"
            )
            status["community_count"] = (
                int(community_rows[0]["count"]) if community_rows else 0
            )
        except (Neo4jError, RuntimeError, ValueError) as error:
            status["neo4j_error"] = str(error)
        try:
            model_names = {
                name.split(":", 1)[0] for name in OllamaClient().list_models()
            }
            required = {
                config.GENERATION_MODEL.split(":", 1)[0],
                config.EMBEDDING_MODEL.split(":", 1)[0],
            }
            status["ollama"] = "ok" if required.issubset(model_names) else "missing_models"
        except RuntimeError as error:
            status["ollama_error"] = str(error)
        return status


def create_service() -> GraphRAGService:
    return GraphRAGService()
