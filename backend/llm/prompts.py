"""English prompts for podcast knowledge extraction and question answering."""

import json
from typing import Any


def extraction_system_prompt() -> str:
    example = {
        "entities": [
            {
                "name": "Ada Lovelace",
                "type": "person",
                "description": "A mathematician discussed in the source.",
            },
            {
                "name": "Analytical Engine",
                "type": "technology",
                "description": "A computing machine discussed in the source.",
            },
        ],
        "relationships": [
            {
                "source": "Ada Lovelace",
                "target": "Analytical Engine",
                "description": "Ada Lovelace wrote notes about the machine.",
                "strength": 8,
            }
        ],
    }
    return (
        "Extract a faithful knowledge graph from the English podcast transcript. Return exactly "
        "one JSON object with arrays named entities and relationships. Each entity must contain "
        "name, type, and description. Suggested types include person, organization, technology, "
        "concept, event, and location. Each relationship must contain source and target names "
        "that exactly match entities in this response, a concise description, and integer "
        "strength from 1 to 10. Copy names from the source and do not infer unsupported facts. "
        "Use empty arrays when nothing can be extracted. Example:\n"
        + json.dumps(example, ensure_ascii=False)
    )


def extraction_user_prompt(
    chunk_text: str,
    *,
    existing_entities: list[str] | None = None,
    existing_relationships: list[dict[str, str]] | None = None,
) -> str:
    prior = ""
    if existing_entities or existing_relationships:
        prior = (
            "\nAlready extracted entities: "
            + ", ".join(existing_entities or [])
            + "\nAlready extracted relationships: "
            + "; ".join(
                f"{item.get('source', '')} -> {item.get('target', '')}: "
                f"{item.get('description', '')}"
                for item in existing_relationships or []
            )
            + "\nCheck whether any important entities or relationships were missed. "
            "Return only additional information explicitly supported by the transcript."
        )
    return f"Transcript excerpt:\n{chunk_text}{prior}"


def extraction_messages(
    chunk_text: str,
    *,
    existing_entities: list[str] | None = None,
    existing_relationships: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": extraction_system_prompt()},
        {
            "role": "user",
            "content": extraction_user_prompt(
                chunk_text,
                existing_entities=existing_entities,
                existing_relationships=existing_relationships,
            ),
        },
    ]


def extraction_repair_messages(
    chunk_text: str,
    previous_response: str,
    validation_error: str,
    *,
    existing_entities: list[str] | None = None,
    existing_relationships: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Repair the extraction as exactly one valid JSON object with entities and "
                "relationships arrays. Every entity needs non-empty name, type, and description. "
                "Every relationship needs source, target, description, and integer strength "
                "between 1 and 10; both endpoints must match entity names. Keep supported facts, "
                "do not invent details, and output JSON only without markdown."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{extraction_user_prompt(chunk_text, existing_entities=existing_entities, existing_relationships=existing_relationships)}"
                f"\n\nValidation issue: {validation_error}\n\nResponse to repair:\n{previous_response}"
            ),
        },
    ]


def final_answer_messages(question: str, context: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Answer the question in English using only the supplied context. State what is "
                "unknown when the context is insufficient. Do not invent facts."
            ),
        },
        {"role": "user", "content": f"Question:\n{question}\n\nContext:\n{context}"},
    ]


def normal_answer_messages(question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Answer the question in English using your internal knowledge only. "
                "Do not imply that you consulted source documents. State uncertainty when needed."
            ),
        },
        {"role": "user", "content": f"Question:\n{question}"},
    ]


def map_summary_messages(question: str, context: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Extract useful information for answering the question. Return one JSON object "
                "with an items array; each item has summary, explanation, and usefulness from "
                "0 to 100. Write in English and do not add facts absent from the context."
            ),
        },
        {"role": "user", "content": f"Question:\n{question}\n\nContext:\n{context}"},
    ]


def community_report_messages(context: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Summarize this podcast knowledge-graph community in exactly one JSON object "
                "with title, summary, rating, and findings. Rating is from 0 to 10. Findings "
                "must contain 1 to 5 objects, each with summary and explanation. Write in English "
                "and use only the supplied entities, relationships, and source context."
            ),
        },
        {"role": "user", "content": context},
    ]


def community_report_repair_messages(
    context: str,
    previous_response: str,
    validation_error: str,
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Repair the response as exactly one JSON object with title, summary, rating, and "
                "1 to 5 findings. Each finding needs non-empty summary and explanation. Rating "
                "must be a number from 0 to 10. Preserve supported information, do not invent "
                "facts, and output JSON only without markdown."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Original context:\n{context}\n\nValidation issue: {validation_error}"
                f"\n\nResponse to repair:\n{previous_response}"
            ),
        },
    ]
