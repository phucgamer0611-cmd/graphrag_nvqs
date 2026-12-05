"""Generate and automatically screen the 30 sensemaking questions."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import config
from backend.indexing.extract import parse_json_object
from backend.llm.ollama_client import OllamaClient

QUESTION_COUNT = 30
PERSONA_COUNT = 5
TASKS_PER_PERSONA = 3
QUESTIONS_PER_TASK = 2
GENERATION_RETRIES = 2
FORBIDDEN_REFERENCES = (
    "this episode",
    "the episode",
    "this transcript",
    "the transcript",
    "these transcripts",
)
SINGLE_EVENT_PATTERNS = (
    r"\bwhat year\b",
    r"\bwhich year\b",
    r"\bwhen did\b",
    r"\bwho founded\b",
    r"\bwhat happened to\b",
    r"\bwhen was\b",
)
BROAD_QUESTION_TERMS = (
    "across",
    "approach",
    "compare",
    "connect",
    "differences",
    "patterns",
    "perspectives",
    "recurring",
    "relationships",
    "themes",
    "trade-offs",
    "trends",
    "ways",
)
ROOT = Path(config.ROOT_DIR)
DEFAULT_OUTPUT = ROOT / "evaluate" / "questions" / "sensemaking_30.jsonl"


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _dataset_description() -> str:
    documents = _jsonl(config.PROCESSED_DIR / "documents.jsonl")
    titles = [
        str(document.get("title") or document.get("doc_id") or "Untitled episode")
        for document in documents
    ]
    return (
        f"A collection of {len(documents)} English technology podcast transcripts. "
        "Each document is a long-form conversation with guests and hosts. Episode titles:\n"
        + "\n".join(f"- {title}" for title in titles)
    )


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _near_duplicate(left: str, right: str) -> bool:
    left_words = set(_normalize(left).split())
    right_words = set(_normalize(right).split())
    if not left_words or not right_words:
        return True
    return len(left_words & right_words) / len(left_words | right_words) >= 0.88


def review_question(
    question: str,
    previous_questions: list[str],
) -> tuple[bool, list[str]]:
    reasons = []
    normalized = question.casefold()
    words = _normalize(question).split()
    if len(words) < 12:
        reasons.append("too_short")
    if not question.rstrip().endswith("?"):
        reasons.append("not_a_question")
    if any(reference in normalized for reference in FORBIDDEN_REFERENCES):
        reasons.append("episode_or_transcript_reference")
    if not any(term in normalized for term in BROAD_QUESTION_TERMS):
        reasons.append("not_broad_or_sensemaking")
    if any(re.search(pattern, normalized) for pattern in SINGLE_EVENT_PATTERNS):
        reasons.append("single_event_lookup")
    if any(_near_duplicate(question, previous) for previous in previous_questions):
        reasons.append("duplicate_or_near_duplicate")
    return not reasons, reasons


def _call_json(llm: Any, system: str, user: str) -> dict[str, Any]:
    raw = llm.chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        json_mode=True,
        temperature=0.4,
        num_predict=2048,
    )
    return parse_json_object(raw)


def _generate_personas(llm: Any, dataset_description: str) -> list[dict[str, str]]:
    result = _call_json(
        llm,
        (
            "Create exactly five distinct, plausible users of an English technology "
            "podcast archive. Return JSON with a personas array; each persona has "
            "id and description. Write in English."
        ),
        dataset_description,
    )
    personas = result.get("personas")
    if not isinstance(personas, list) or len(personas) != PERSONA_COUNT:
        raise ValueError(f"Persona generation must return exactly {PERSONA_COUNT} personas.")
    normalized = []
    for index, persona in enumerate(personas, start=1):
        if not isinstance(persona, dict) or not str(persona.get("description", "")).strip():
            raise ValueError(f"Persona {index} is missing a description.")
        normalized.append(
            {
                "id": f"persona_{index}",
                "description": str(persona["description"]).strip(),
            }
        )
    return normalized


def _generate_tasks(llm: Any, persona: dict[str, str], dataset_description: str) -> list[str]:
    result = _call_json(
        llm,
        (
            "Generate exactly three distinct research tasks for this persona using the "
            "entire podcast collection. Return JSON with a tasks array of three strings. "
            "Tasks must involve synthesis across documents, not a single fact lookup. "
            "Write in English."
        ),
        f"Collection:\n{dataset_description}\n\nPersona:\n{persona['description']}",
    )
    tasks = result.get("tasks")
    if (
        not isinstance(tasks, list)
        or len(tasks) != TASKS_PER_PERSONA
        or not all(isinstance(task, str) and task.strip() for task in tasks)
    ):
        raise ValueError(
            f"Task generation for {persona['id']} must return exactly "
            f"{TASKS_PER_PERSONA} non-empty tasks."
        )
    if len({_normalize(task) for task in tasks}) != TASKS_PER_PERSONA:
        raise ValueError(f"Task generation for {persona['id']} returned duplicates.")
    return [task.strip() for task in tasks]


def _questions_for_task(
    llm: Any,
    persona: dict[str, str],
    task: str,
    dataset_description: str,
    previous_questions: list[str],
) -> list[tuple[str, list[str]]]:
    system = (
        "Write exactly two distinct, self-contained English sensemaking questions for the "
        "given user and task. Each question must require synthesis across the podcast "
        "collection, not ask for one event or one fact. Never say 'this episode', 'the "
        "episode', 'this transcript', or 'the transcript'. Return JSON with a questions "
        "array of two strings."
    )
    prompt = (
        f"Collection:\n{dataset_description}\n\nPersona:\n{persona['description']}"
        f"\n\nResearch task:\n{task}"
    )
    accepted: list[tuple[str, list[str]]] = []
    for attempt in range(GENERATION_RETRIES + 1):
        result = _call_json(llm, system, prompt)
        candidates = result.get("questions")
        if not isinstance(candidates, list):
            candidates = []
        for candidate in candidates:
            if not isinstance(candidate, str):
                continue
            question = candidate.strip()
            valid, reasons = review_question(
                question,
                previous_questions + [value for value, _ in accepted],
            )
            if valid:
                accepted.append((question, []))
            if len(accepted) == QUESTIONS_PER_TASK:
                return accepted
        if attempt < GENERATION_RETRIES:
            prompt = (
                f"Collection:\n{dataset_description}\n\nPersona:\n{persona['description']}"
                f"\n\nResearch task:\n{task}\n\nGenerate {QUESTIONS_PER_TASK - len(accepted)} "
                "replacement questions. They must pass these checks: at least 12 words, "
                "end in a question mark, be broad synthesis questions, avoid episode or "
                "transcript references, and differ from these rejected candidates: "
                + json.dumps([candidate for candidate in candidates if isinstance(candidate, str)])
                + ". Return JSON with a questions array."
            )
    raise ValueError(
        f"Could not generate {QUESTIONS_PER_TASK} valid questions for task {task!r} "
        f"after {GENERATION_RETRIES + 1} attempts."
    )


def generate_questions(llm: Any) -> list[dict[str, Any]]:
    description = _dataset_description()
    personas = _generate_personas(llm, description)
    questions: list[dict[str, Any]] = []
    for persona in personas:
        tasks = _generate_tasks(llm, persona, description)
        for task_index, task in enumerate(tasks, start=1):
            generated = _questions_for_task(
                llm,
                persona,
                task,
                description,
                [item["question"] for item in questions],
            )
            for question_text, _ in generated:
                valid, reasons = review_question(
                    question_text,
                    [item["question"] for item in questions],
                )
                if not valid:
                    raise ValueError(
                        f"Question passed generation but failed final review: {reasons}"
                    )
                questions.append(
                    {
                        "question_id": f"q{len(questions) + 1:03d}",
                        "persona_id": persona["id"],
                        "persona": persona["description"],
                        "task_id": f"{persona['id']}_task_{task_index}",
                        "task": task,
                        "question": question_text,
                        "auto_review": "passed",
                        "reviewed": False,
                        "review_status": "awaiting_human",
                    }
                )
    if len(questions) != QUESTION_COUNT:
        raise RuntimeError(f"Expected {QUESTION_COUNT} questions, generated {len(questions)}.")
    return questions


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    questions = generate_questions(OllamaClient())
    _write_jsonl(args.output, questions)
    print(
        json.dumps(
            {
                "questions": len(questions),
                "reviewed_by_human": False,
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
