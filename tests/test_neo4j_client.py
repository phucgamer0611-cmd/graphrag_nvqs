import re

import pytest

from backend.graph.neo4j_client import Neo4jClient, validate_read_only_query


@pytest.mark.parametrize(
    "query",
    [
        "CREATE (n:Entity)",
        "MATCH (n) SET n.name = 'x' RETURN n",
        "MATCH (n) DETACH DELETE n",
        "MERGE (n:Entity {key: 'x'})",
        "REMOVE n.name",
        "DROP INDEX example",
        "LOAD CSV FROM 'file:///tmp.csv' AS row RETURN row",
        "CALL dbms.components() YIELD name RETURN name",
        "CALL { MATCH (n) RETURN n } IN TRANSACTIONS",
        "MATCH (n) RETURN n; CREATE (:Entity)",
    ],
)
def test_read_only_filter_rejects_mutation_and_multi_statement(query):
    with pytest.raises(ValueError):
        validate_read_only_query(query)


def test_read_only_filter_ignores_comments_and_string_literals():
    validate_read_only_query(
        "MATCH (n) // CREATE (x)\n"
        "WHERE n.name = 'SET DROP DELETE' "
        "/* MERGE (x) */ RETURN n"
    )
    validate_read_only_query("RETURN 'LOAD CSV CREATE' AS example")


def test_read_only_filter_rejects_call_transactions_case_insensitively():
    with pytest.raises(ValueError, match="IN TRANSACTIONS"):
        validate_read_only_query("cAlL { RETURN 1 } iN /*comment*/ TRANSACTIONS")


class FakeResult:
    def __init__(self, rows=None):
        self.rows = rows or []

    def data(self):
        return self.rows

    def consume(self):
        return None


class FakeTransaction:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def run(self, query, parameters=None):
        self.calls.append((query, parameters or {}))
        return FakeResult(self.rows)


class FakeSession:
    def __init__(self, driver, rows=None):
        self.driver = driver
        self.tx = FakeTransaction(rows)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def execute_read(self, callback):
        return callback(self.tx)

    def execute_write(self, callback):
        return callback(self.tx)

    def begin_transaction(self, timeout=None):
        self.driver.transaction_timeouts.append(timeout)
        return self.tx

    def run(self, query):
        self.driver.schema_statements.append(query)
        return FakeResult()


class FakeDriver:
    def __init__(self):
        self.schema_statements = []
        self.transaction_timeouts = []
        self.closed = False

    def session(self, database=None):
        return FakeSession(self)

    def close(self):
        self.closed = True

    def verify_connectivity(self):
        return None


def test_client_read_query_uses_read_transaction_and_optional_limit():
    driver = FakeDriver()
    client = Neo4jClient(driver=driver)
    assert client.read_only_query("RETURN 1 AS one", limit=3) == []
    assert driver.transaction_timeouts == [15]
    with pytest.raises(ValueError, match="limit riêng"):
        client.read_only_query("RETURN 1 LIMIT 2", limit=3)
    with pytest.raises(ValueError, match="SET"):
        client.read_only_query("MATCH (n) SET n.x = 1 RETURN n")


def test_client_batches_rows_and_validates_batch_size():
    client = Neo4jClient(driver=FakeDriver())
    assert client.write_batch("UNWIND $rows AS row RETURN row", [{"id": i} for i in range(5)], 2) == 5
    with pytest.raises(ValueError, match="batch_size"):
        client.write_batch("UNWIND $rows AS row RETURN row", [], 0)


def test_schema_uses_configured_embedding_dimension(tmp_path, monkeypatch):
    import backend.graph.neo4j_client as module

    path = tmp_path / "schema.cypher"
    path.write_text("CREATE VECTOR INDEX example FOR (n:Chunk) ON (n.embedding) OPTIONS {vector: {{EMBED_DIM}}};", encoding="utf-8")
    monkeypatch.setattr(module.config, "EMBED_DIM", 384)
    driver = FakeDriver()
    Neo4jClient(driver=driver).ensure_schema(path)
    assert len(driver.schema_statements) == 1
    assert "384" in driver.schema_statements[0]
    assert not re.search(r"\{\{EMBED_DIM\}\}", driver.schema_statements[0])
