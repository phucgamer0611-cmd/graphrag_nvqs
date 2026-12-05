"""Merge chunk extractions and persist the podcast knowledge graph."""

from collections import Counter, defaultdict
from typing import Any

from backend.graph.neo4j_client import Neo4jClient
from backend.indexing.extract import normalize_entity_key

ENTITY_BATCH = """
UNWIND $rows AS row
MERGE (entity:Entity {entity_id: row.entity_id})
SET entity.name = row.name,
    entity.type = row.type,
    entity.description = row.description
"""

MENTION_BATCH = """
UNWIND $rows AS row
MATCH (chunk:Chunk {chunk_id: row.chunk_id})
MATCH (entity:Entity {entity_id: row.entity_id})
MERGE (chunk)-[:MENTIONS]->(entity)
"""

RELATED_BATCH = """
UNWIND $rows AS row
MATCH (source:Entity {entity_id: row.source_id})
MATCH (target:Entity {entity_id: row.target_id})
MERGE (source)-[relationship:RELATED]->(target)
SET relationship.description = row.description,
    relationship.weight = row.weight
"""


def _joined_description(values: list[str], limit: int = 800) -> str:
    unique = []
    seen = set()
    for value in values:
        normalized = " ".join(str(value).split())
        if normalized and normalized.casefold() not in seen:
            unique.append(normalized)
            seen.add(normalized.casefold())
    return "; ".join(unique)[:limit]


def merge_extractions(
    extractions: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Deduplicate entities and relationships by normalized podcast entity id."""
    entity_names: dict[str, Counter[str]] = defaultdict(Counter)
    entity_types: dict[str, Counter[str]] = defaultdict(Counter)
    entity_descriptions: dict[str, list[str]] = defaultdict(list)
    mentions: set[tuple[str, str]] = set()
    relation_descriptions: dict[tuple[str, str], list[str]] = defaultdict(list)
    relation_weights: Counter[tuple[str, str]] = Counter()

    for chunk_id, extraction in extractions.items():
        local_entities: dict[str, dict[str, Any]] = {}
        for entity in extraction.get("entities", []):
            name = str(entity.get("name", "")).strip()
            if not name:
                continue
            entity_id = normalize_entity_key(name)
            local_entities[entity_id] = entity
            entity_names[entity_id][name] += 1
            if entity.get("type"):
                entity_types[entity_id][str(entity["type"]).strip()] += 1
            entity_descriptions[entity_id].append(str(entity.get("description", "")))
            mentions.add((chunk_id, entity_id))

        for relationship in extraction.get("relationships", []):
            source_id = normalize_entity_key(
                str(relationship.get("source_id") or relationship.get("source", ""))
            )
            target_id = normalize_entity_key(
                str(relationship.get("target_id") or relationship.get("target", ""))
            )
            if (
                source_id == target_id
                or source_id not in local_entities
                or target_id not in local_entities
            ):
                continue
            pair = tuple(sorted((source_id, target_id)))
            relation_descriptions[pair].append(str(relationship.get("description", "")))
            relation_weights[pair] += float(
                relationship.get("strength", relationship.get("weight", 1))
            )

    entities = []
    for entity_id in sorted(entity_names):
        names = entity_names[entity_id]
        types = entity_types[entity_id]
        chosen_name = min(names, key=lambda value: (-names[value], value.casefold(), value))
        chosen_type = (
            min(types, key=lambda value: (-types[value], value.casefold()))
            if types
            else "concept"
        )
        entities.append(
            {
                "entity_id": entity_id,
                "name": chosen_name,
                "type": chosen_type,
                "description": _joined_description(entity_descriptions[entity_id]),
            }
        )

    relationships = [
        {
            "source_id": source_id,
            "target_id": target_id,
            "description": _joined_description(relation_descriptions[(source_id, target_id)]),
            "weight": relation_weights[(source_id, target_id)],
        }
        for source_id, target_id in sorted(relation_weights)
    ]
    return {
        "entities": entities,
        "mentions": [
            {"chunk_id": chunk_id, "entity_id": entity_id}
            for chunk_id, entity_id in sorted(mentions)
        ],
        "relationships": relationships,
    }


def write_graph(
    client: Neo4jClient,
    graph_data: dict[str, list[dict[str, Any]]],
    batch_size: int = 500,
) -> dict[str, int]:
    """Write all entities before their mention and relationship edges."""
    counts = {
        "entities": client.write_batch(ENTITY_BATCH, graph_data["entities"], batch_size),
        "mentions": client.write_batch(MENTION_BATCH, graph_data["mentions"], batch_size),
        "relationships": client.write_batch(
            RELATED_BATCH,
            graph_data["relationships"],
            batch_size,
        ),
    }
    return counts
