"""Gộp thực thể và quan hệ rồi ghi chúng vào Neo4j theo lô."""

from collections import Counter, defaultdict
from typing import Any

from backend.graph.neo4j_client import Neo4jClient
from backend.indexing.extract import normalize_entity_key

ENTITY_BATCH = """
UNWIND $rows AS row
MERGE (entity:Entity {key: row.key})
SET entity.name = row.name,
    entity.type = row.type,
    entity.description = row.description
"""

MENTION_BATCH = """
UNWIND $rows AS row
MATCH (chunk:Chunk {chunk_id: row.chunk_id})
MATCH (entity:Entity {key: row.entity_key})
MERGE (chunk)-[:MENTIONS]->(entity)
"""

RELATED_BATCH = """
UNWIND $rows AS row
MATCH (source:Entity {key: row.source_key})
MATCH (target:Entity {key: row.target_key})
MERGE (source)-[relationship:RELATED]->(target)
SET relationship.description = row.description,
    relationship.weight = row.weight
"""


def _joined_description(values: list[str], limit: int = 400) -> str:
    unique = []
    seen = set()
    for value in values:
        normalized = " ".join(str(value).split())
        if normalized and normalized not in seen:
            unique.append(normalized)
            seen.add(normalized)
    return "; ".join(unique)[:limit]


def merge_extractions(
    extractions: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Gộp bản trích xuất theo khóa chuẩn hóa và tổng hợp trọng số quan hệ."""
    entity_names: dict[str, Counter[str]] = defaultdict(Counter)
    entity_types: dict[str, Counter[str]] = defaultdict(Counter)
    entity_descriptions: dict[str, list[str]] = defaultdict(list)
    mentions: set[tuple[str, str]] = set()
    relation_descriptions: dict[tuple[str, str], list[str]] = defaultdict(list)
    relation_weights: Counter[tuple[str, str]] = Counter()

    for chunk_id, extraction in extractions.items():
        for entity in extraction.get("entities", []):
            name = str(entity.get("name", "")).strip()
            if not name:
                continue
            key = normalize_entity_key(name)
            entity_names[key][name] += 1
            if entity.get("type"):
                entity_types[key][str(entity["type"]).strip()] += 1
            entity_descriptions[key].append(str(entity.get("description", "")))
            mentions.add((chunk_id, key))
        for relationship in extraction.get("relationships", []):
            source = normalize_entity_key(str(relationship.get("source", "")))
            target = normalize_entity_key(str(relationship.get("target", "")))
            if source == target or not source or not target:
                continue
            pair = tuple(sorted((source, target)))
            relation_descriptions[pair].append(str(relationship.get("description", "")))
            relation_weights[pair] += float(relationship.get("strength", relationship.get("weight", 1)))

    entities = []
    for key in sorted(entity_names):
        names = entity_names[key]
        types = entity_types[key]
        chosen_name = min(names, key=lambda value: (-names[value], value.casefold(), value))
        chosen_type = min(types, key=lambda value: (-types[value], value.casefold())) if types else "khác"
        entities.append(
            {
                "key": key,
                "name": chosen_name,
                "type": chosen_type,
                "description": _joined_description(entity_descriptions[key]),
            }
        )

    relationships = []
    for source_key, target_key in sorted(relation_weights):
        relationships.append(
            {
                "source_key": source_key,
                "target_key": target_key,
                "description": _joined_description(relation_descriptions[(source_key, target_key)]),
                "weight": relation_weights[(source_key, target_key)],
            }
        )
    return {
        "entities": entities,
        "mentions": [
            {"chunk_id": chunk_id, "entity_key": key}
            for chunk_id, key in sorted(mentions)
        ],
        "relationships": relationships,
    }


def write_graph(
    client: Neo4jClient,
    graph_data: dict[str, list[dict[str, Any]]],
    batch_size: int = 500,
) -> dict[str, int]:
    counts = {
        "entities": client.write_batch(ENTITY_BATCH, graph_data["entities"], batch_size),
        "mentions": client.write_batch(MENTION_BATCH, graph_data["mentions"], batch_size),
        "relationships": client.write_batch(RELATED_BATCH, graph_data["relationships"], batch_size),
    }
    return counts
