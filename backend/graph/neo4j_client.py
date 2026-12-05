"""Kết nối Neo4j, quản lý lược đồ và giới hạn truy vấn chỉ đọc."""

import re
from pathlib import Path
from typing import Any, Iterable

from neo4j import GraphDatabase

import config

_FORBIDDEN_WORDS = {"CREATE", "MERGE", "DELETE", "SET", "REMOVE", "DROP"}
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|;")


def _mask_comments_and_literals(query: str) -> str:
    """Ẩn literal và chú thích trước khi kiểm tra token Cypher."""
    masked = list(query)
    index = 0
    length = len(query)
    while index < length:
        char = query[index]
        if char in ("'", '"', "`"):
            quote = char
            masked[index] = " "
            index += 1
            while index < length:
                if query[index] == "\\" and quote != "`" and index + 1 < length:
                    masked[index] = masked[index + 1] = " "
                    index += 2
                    continue
                if query[index] == quote:
                    masked[index] = " "
                    if quote != "`" and index + 1 < length and query[index + 1] == quote:
                        masked[index + 1] = " "
                        index += 2
                        continue
                    index += 1
                    break
                masked[index] = " "
                index += 1
            continue
        if query.startswith("//", index):
            while index < length and query[index] != "\n":
                masked[index] = " "
                index += 1
            continue
        if query.startswith("/*", index):
            masked[index] = masked[index + 1] = " "
            index += 2
            while index < length and not query.startswith("*/", index):
                masked[index] = " "
                index += 1
            if index < length:
                masked[index] = masked[index + 1] = " "
                index += 2
            continue
        index += 1
    return "".join(masked)


def validate_read_only_query(query: str) -> None:
    """Từ chối các mệnh đề ghi và đường nạp dữ liệu trong câu truy vấn."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Câu truy vấn Cypher không được để trống.")
    tokens = [match.group(0).upper() for match in _TOKEN_RE.finditer(_mask_comments_and_literals(query))]
    forbidden = _FORBIDDEN_WORDS.intersection(tokens)
    if forbidden:
        word = sorted(forbidden)[0]
        raise ValueError(f"Truy vấn chỉ đọc không cho phép từ khóa {word}.")
    if tokens.count(";") > 1 or (";" in tokens and tokens[-1] != ";"):
        raise ValueError("Truy vấn chỉ đọc chỉ chấp nhận một câu Cypher.")
    for index, token in enumerate(tokens):
        if token == "CALL" and index + 1 < len(tokens) and tokens[index + 1] == "DBMS":
            raise ValueError("Truy vấn chỉ đọc không cho phép CALL dbms.")
        if token == "LOAD" and index + 1 < len(tokens) and tokens[index + 1] == "CSV":
            raise ValueError("Truy vấn chỉ đọc không cho phép LOAD CSV.")
        if token == "CALL":
            end = tokens.index(";", index) if ";" in tokens[index:] else len(tokens)
            for position in range(index + 1, end - 1):
                if tokens[position : position + 2] == ["IN", "TRANSACTIONS"]:
                    raise ValueError("Truy vấn chỉ đọc không cho phép CALL ... IN TRANSACTIONS.")


class Neo4jClient:
    def __init__(
        self,
        uri: str = config.NEO4J_URI,
        username: str = config.NEO4J_USER,
        password: str = config.NEO4J_PASSWORD,
        database: str = config.NEO4J_DATABASE,
        driver: Any | None = None,
    ) -> None:
        if driver is None and not password:
            raise ValueError("NEO4J_PASSWORD chưa được đặt. Hãy sao chép .env.example thành .env và đặt mật khẩu.")
        self.database = database
        self.driver = driver or GraphDatabase.driver(uri, auth=(username, password))

    def __enter__(self) -> "Neo4jClient":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        self.driver.close()

    def verify_connectivity(self) -> None:
        self.driver.verify_connectivity()

    def ensure_schema(self, schema_path: Path | None = None) -> None:
        path = schema_path or Path(__file__).with_name("schema.cypher")
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy lược đồ Neo4j: {path}")
        source = path.read_text(encoding="utf-8").replace("{{EMBED_DIM}}", str(config.EMBED_DIM))
        statements = [statement.strip() for statement in source.split(";") if statement.strip()]
        with self.driver.session(database=self.database) as session:
            for statement in statements:
                session.run(statement).consume()

    def write_query(self, query: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self.driver.session(database=self.database) as session:
            result = session.execute_write(
                lambda tx: list(tx.run(query, parameters or {}).data())
            )
        return result

    def write_batch(
        self,
        query: str,
        rows: Iterable[dict[str, Any]],
        batch_size: int = 500,
    ) -> int:
        if batch_size < 1:
            raise ValueError("batch_size phải lớn hơn 0.")
        batch: list[dict[str, Any]] = []
        written = 0
        for row in rows:
            batch.append(row)
            if len(batch) == batch_size:
                self.write_query(query, {"rows": batch})
                written += len(batch)
                batch = []
        if batch:
            self.write_query(query, {"rows": batch})
            written += len(batch)
        return written

    def read_only_query(
        self,
        cypher: str,
        params: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        validate_read_only_query(cypher)
        if limit is not None:
            if limit < 1:
                raise ValueError("Giới hạn kết quả phải lớn hơn 0.")
            if re.search(r"\bLIMIT\b", _mask_comments_and_literals(cypher), re.IGNORECASE):
                raise ValueError("Không truyền limit riêng khi câu truy vấn đã có LIMIT.")
            cypher = f"{cypher.rstrip().rstrip(';')} LIMIT {int(limit)}"
        with self.driver.session(database=self.database) as session:
            with session.begin_transaction(timeout=config.NEO4J_READ_TIMEOUT) as transaction:
                return list(transaction.run(cypher, params or {}).data())

    def stats(self) -> dict[str, Any]:
        nodes = self.read_only_query(
            "MATCH (node) UNWIND labels(node) AS label RETURN label, count(*) AS count ORDER BY label"
        )
        relationships = self.read_only_query(
            "MATCH ()-[relationship]->() RETURN type(relationship) AS type, "
            "count(*) AS count ORDER BY type"
        )
        return {
            "nodes": {row["label"]: row["count"] for row in nodes},
            "relationships": {row["type"]: row["count"] for row in relationships},
        }

    def reset_project_graph(self) -> None:
        self.write_query("MATCH (node) DETACH DELETE node")
