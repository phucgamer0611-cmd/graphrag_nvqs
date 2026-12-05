"""Trích xuất và lưu cache thực thể, quan hệ từ từng chunk."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import config
from backend.llm.prompts import extraction_messages, extraction_repair_messages

EXTRACTION_REPAIR_RETRIES = 2

def normalize_entity_key(name: str) -> str:
    normalized = unicodedata.normalize("NFC", " ".join(name.split())).lower()
    if not normalized:
        raise ValueError("Tên thực thể không được để trống.")
    return normalized


def parse_json_object(response: str) -> dict[str, Any]:
    if not isinstance(response, str) or not response.strip():
        raise ValueError("Mô hình trả JSON rỗng.")
    text = response.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    candidates = [text]
    start = text.find("{")
    if start >= 0:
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
                    candidates.append(text[start : index + 1])
                    break

    last_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            value = json.loads(repaired)
        except json.JSONDecodeError as error:
            last_error = error
            continue
        if not isinstance(value, dict):
            raise ValueError("JSON trích xuất phải là một object.")
        return value
    raise ValueError(f"Không phân tích được object JSON của mô hình: {last_error}")


def _validate_extraction(value: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("JSON trích xuất phải là một object.")
    entities = value.get("entities", [])
    relationships = value.get("relationships", [])
    if not isinstance(entities, list) or not isinstance(relationships, list):
        raise ValueError("JSON phải có entities và relationships dạng danh sách.")
    checked_entities = []
    seen_entities = set()
    for entity in entities:
        if not isinstance(entity, dict):
            raise ValueError("Mỗi thực thể phải là một object.")
        name = str(entity.get("name", "")).strip()
        entity_type = str(entity.get("type", "")).strip()
        description = str(entity.get("description", "")).strip()
        if not name or not entity_type:
            raise ValueError("Mỗi thực thể cần name và type không rỗng.")
        key = normalize_entity_key(name)
        if key in seen_entities:
            continue
        seen_entities.add(key)
        checked_entities.append(
            {"name": name, "key": key, "type": entity_type, "description": description}
        )

    checked_relationships = []
    seen_relationships = set()
    entity_names = {entity["name"] for entity in checked_entities}
    skipped_relationship_count = int(value.get("skipped_relationship_count", 0))
    for relationship in relationships:
        if not isinstance(relationship, dict):
            skipped_relationship_count += 1
            continue
        source = str(relationship.get("source", "")).strip()
        target = str(relationship.get("target", "")).strip()
        description = str(relationship.get("description", "")).strip()
        if not source or not target or not description:
            skipped_relationship_count += 1
            continue
        try:
            strength = float(relationship.get("strength", relationship.get("weight", 1)))
        except (TypeError, ValueError):
            skipped_relationship_count += 1
            continue
        if not 1 <= strength <= 10:
            skipped_relationship_count += 1
            continue
        signature = (
            normalize_entity_key(source),
            normalize_entity_key(target),
            description,
        )
        if signature in seen_relationships:
            continue
        seen_relationships.add(signature)
        checked_relationships.append(
            {
                "source": source,
                "target": target,
                "source_key": normalize_entity_key(source),
                "target_key": normalize_entity_key(target),
                "description": description,
                "strength": strength,
                "endpoints_missing": source not in entity_names or target not in entity_names,
            }
        )
    result = {"entities": checked_entities, "relationships": checked_relationships}
    if skipped_relationship_count:
        result["skipped_relationship_count"] = skipped_relationship_count
    return result


def _cache_key(chunk: dict[str, Any], model: str, language: str, max_gleaning: int) -> str:
    payload = "\0".join(
        (model, language, str(max_gleaning), str(chunk.get("chunk_id", "")), str(chunk.get("text", "")))
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_chunk(
    chunk: dict[str, Any],
    llm: Any,
    *,
    max_gleaning: int = config.GLEANING,
    cache_dir: Path | None = None,
    language: str = "Vietnamese",
) -> dict[str, Any]:
    if max_gleaning < 0:
        raise ValueError("max_gleaning không được nhỏ hơn 0.")
    text = str(chunk.get("text", "")).strip()
    chunk_id = str(chunk.get("chunk_id", "")).strip()
    if not chunk_id or not text:
        raise ValueError("Chunk cần có chunk_id và text không rỗng.")

    model = str(getattr(llm, "model", llm.__class__.__name__))
    target_cache = cache_dir or config.GRAPH_CACHE_DIR / "extractions"
    target_cache.mkdir(parents=True, exist_ok=True)
    cache_path = target_cache / f"{_cache_key(chunk, model, language, max_gleaning)}.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return _validate_extraction(cached)

    result = {"entities": [], "relationships": [], "skipped_relationship_count": 0}
    entity_keys: set[str] = set()
    relationship_keys: set[tuple[str, str, str]] = set()
    for round_index in range(max_gleaning + 1):
        existing_entities = [item["name"] for item in result["entities"]] if round_index else None
        existing_relationships = result["relationships"] if round_index else None
        messages = extraction_messages(
            text,
            language=language,
            existing_entities=existing_entities,
            existing_relationships=existing_relationships,
        )
        for repair_attempt in range(EXTRACTION_REPAIR_RETRIES + 1):
            raw = llm.chat(messages, json_mode=True, temperature=0.0, num_predict=4096)
            try:
                parsed = _validate_extraction(parse_json_object(raw) if isinstance(raw, str) else raw)
                break
            except ValueError as error:
                if repair_attempt >= EXTRACTION_REPAIR_RETRIES:
                    raise
                messages = extraction_repair_messages(
                    text,
                    raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False),
                    str(error),
                    existing_entities=existing_entities,
                    existing_relationships=existing_relationships,
                    language=language,
                )
        added = 0
        for entity in parsed["entities"]:
            if entity["key"] not in entity_keys:
                result["entities"].append(entity)
                entity_keys.add(entity["key"])
                added += 1
        for relationship in parsed["relationships"]:
            signature = (
                relationship["source_key"],
                relationship["target_key"],
                relationship["description"],
            )
            if signature not in relationship_keys:
                result["relationships"].append(relationship)
                relationship_keys.add(signature)
                added += 1
        result["skipped_relationship_count"] += int(parsed.get("skipped_relationship_count", 0))
        if round_index and added == 0:
            break
    if not result["skipped_relationship_count"]:
        result.pop("skipped_relationship_count")
    cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
