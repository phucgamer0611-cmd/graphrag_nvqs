"""Extract, validate, and cache entities and relationships from podcast chunks."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import config
from backend.llm.prompts import extraction_messages, extraction_repair_messages

EXTRACTION_REPAIR_RETRIES = 2
CACHE_VERSION = "podcast-extraction-v3"


def normalize_entity_key(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", " ".join(name.split())).casefold()
    normalized = re.sub(r"^[^\w]+|[^\w]+$", "", normalized, flags=re.UNICODE)
    normalized = re.sub(r"^the\s+", "", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"^[^\w]+|[^\w]+$", "", normalized, flags=re.UNICODE)
    if not normalized:
        raise ValueError("Entity name cannot be empty.")
    return normalized


def parse_json_object(response: str) -> dict[str, Any]:
    if not isinstance(response, str) or not response.strip():
        raise ValueError("The model returned empty JSON.")
    text = response.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found in the model response.")

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidate = re.sub(r",\s*([}\]])", r"\1", text[start : index + 1])
                value = json.loads(candidate)
                if not isinstance(value, dict):
                    raise ValueError("The extraction JSON must be an object.")
                return value
    raise ValueError("The model response contains an incomplete JSON object.")


def _validate_extraction(
    value: dict[str, Any],
    known_entities: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("The extraction response must be a JSON object.")
    if "entities" not in value or "relationships" not in value:
        raise ValueError("JSON must include entities and relationships arrays.")
    raw_entities = value["entities"]
    raw_relationships = value["relationships"]
    if not isinstance(raw_entities, list) or not isinstance(raw_relationships, list):
        raise ValueError("entities and relationships must be arrays.")

    entities: list[dict[str, str]] = []
    seen_entities: set[str] = set()
    invalid_items = 0
    for item in raw_entities:
        if not isinstance(item, dict):
            invalid_items += 1
            continue
        name = str(item.get("name", "")).strip()
        entity_type = str(item.get("type", "")).strip()
        description = str(item.get("description", "")).strip()
        if not name or not entity_type:
            invalid_items += 1
            continue
        entity_id = normalize_entity_key(name)
        if entity_id in seen_entities:
            continue
        seen_entities.add(entity_id)
        entities.append(
            {
                "entity_id": entity_id,
                "name": name,
                "type": entity_type,
                "description": description,
            }
        )

    known = set(known_entities or ()) | seen_entities
    relationships: list[dict[str, Any]] = []
    seen_relationships: set[tuple[str, str, str]] = set()
    skipped_relationship_count = int(value.get("skipped_relationship_count", 0) or 0)
    for item in raw_relationships:
        if not isinstance(item, dict):
            skipped_relationship_count += 1
            invalid_items += 1
            continue
        source = str(item.get("source", "")).strip()
        target = str(item.get("target", "")).strip()
        description = str(item.get("description", "")).strip()
        try:
            strength = float(item.get("strength", item.get("weight", 1)))
        except (TypeError, ValueError):
            skipped_relationship_count += 1
            invalid_items += 1
            continue
        if (
            not source
            or not target
            or not description
            or not 1 <= strength <= 10
        ):
            skipped_relationship_count += 1
            invalid_items += 1
            continue
        source_id = normalize_entity_key(source)
        target_id = normalize_entity_key(target)
        if source_id not in known or target_id not in known:
            skipped_relationship_count += 1
            invalid_items += 1
            continue
        signature = (source_id, target_id, description.casefold())
        if signature in seen_relationships:
            continue
        seen_relationships.add(signature)
        relationships.append(
            {
                "source": source,
                "target": target,
                "source_id": source_id,
                "target_id": target_id,
                "description": description,
                "strength": strength,
            }
        )
    result: dict[str, Any] = {
        "entities": entities,
        "relationships": relationships,
        "skipped_relationship_count": skipped_relationship_count,
        "invalid_item_count": invalid_items,
    }
    return result


def _cache_key(chunk: dict[str, Any], model: str, language: str, max_gleaning: int) -> str:
    payload = "\0".join(
        (
            CACHE_VERSION,
            model,
            language,
            str(max_gleaning),
            str(config.CTX_TOKENS),
            str(chunk.get("chunk_id", "")),
            str(chunk.get("text", "")),
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_chunk(
    chunk: dict[str, Any],
    llm: Any,
    *,
    max_gleaning: int = config.GLEANING,
    cache_dir: Path | None = None,
    language: str = "English",
) -> dict[str, Any]:
    if max_gleaning < 0:
        raise ValueError("max_gleaning cannot be negative.")
    text = str(chunk.get("text", "")).strip()
    chunk_id = str(chunk.get("chunk_id", "")).strip()
    if not chunk_id or not text:
        raise ValueError("A chunk needs non-empty chunk_id and text.")

    model = str(getattr(llm, "model", llm.__class__.__name__))
    target_cache = cache_dir or config.GRAPH_CACHE_DIR / "extractions"
    target_cache.mkdir(parents=True, exist_ok=True)
    cache_path = target_cache / f"{_cache_key(chunk, model, language, max_gleaning)}.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("cache_version") == CACHE_VERSION:
            return cached

    result: dict[str, Any] = {
        "entities": [],
        "relationships": [],
        "skipped_relationship_count": 0,
        "low_quality": False,
        "validation_errors": [],
    }
    known_entities: set[str] = set()
    seen_relationships: set[tuple[str, str, str]] = set()
    for round_index in range(max_gleaning + 1):
        existing_entities = [item["name"] for item in result["entities"]] if round_index else None
        existing_relationships = result["relationships"] if round_index else None
        messages = extraction_messages(
            text,
            existing_entities=existing_entities,
            existing_relationships=existing_relationships,
        )
        parsed_result: dict[str, Any] | None = None
        raw_response = ""
        last_error: str | None = None
        for repair_attempt in range(EXTRACTION_REPAIR_RETRIES + 1):
            raw_response = llm.chat(
                messages,
                json_mode=True,
                temperature=0.0,
                num_predict=4096,
            )
            try:
                parsed_result = _validate_extraction(
                    parse_json_object(raw_response),
                    known_entities,
                )
                if parsed_result["invalid_item_count"]:
                    last_error = (
                        f"{parsed_result['invalid_item_count']} malformed or unsupported items"
                    )
                else:
                    last_error = None
                    break
            except (ValueError, json.JSONDecodeError) as error:
                last_error = str(error)
                parsed_result = None
            if repair_attempt < EXTRACTION_REPAIR_RETRIES:
                messages = extraction_repair_messages(
                    text,
                    raw_response,
                    last_error,
                    existing_entities=existing_entities,
                    existing_relationships=existing_relationships,
                )
            else:
                result["low_quality"] = True

        if parsed_result is None:
            if last_error and last_error not in result["validation_errors"]:
                result["validation_errors"].append(last_error)
            continue
        result["skipped_relationship_count"] += parsed_result["skipped_relationship_count"]
        if parsed_result["invalid_item_count"]:
            result["low_quality"] = True
            result["validation_errors"].append(
                f"{parsed_result['invalid_item_count']} malformed or unsupported items"
            )
        for entity in parsed_result["entities"]:
            if entity["entity_id"] not in known_entities:
                result["entities"].append(entity)
                known_entities.add(entity["entity_id"])
        for relationship in parsed_result["relationships"]:
            signature = (
                relationship["source_id"],
                relationship["target_id"],
                relationship["description"].casefold(),
            )
            if signature not in seen_relationships:
                result["relationships"].append(relationship)
                seen_relationships.add(signature)
        if round_index and not parsed_result["entities"] and not parsed_result["relationships"]:
            break

    result.pop("invalid_item_count", None)
    result["cache_version"] = CACHE_VERSION
    cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
