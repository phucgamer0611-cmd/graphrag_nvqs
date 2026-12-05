"""Blinded CLI tools for source-grounded pairwise answer judging."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import config

ROOT = Path(config.ROOT_DIR)
PENDING_PATH = ROOT / "evaluate" / "work" / "pending.jsonl"
KEY_PATH = ROOT / "evaluate" / "work" / "key.json"
VERDICTS_PATH = ROOT / "evaluate" / "work" / "verdicts.jsonl"
SOURCE_PATH = config.PROCESSED_DIR / "chunks_paper600.jsonl"
CRITERIA = ("comprehensiveness", "diversity", "empowerment", "directness")
WINNERS = {"A", "B", "tie"}
CLAIM_STATUSES = {"supported", "unsupported", "unclear"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation file: {path}")
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _load_pending(path: Path = PENDING_PATH) -> list[dict[str, Any]]:
    return _read_jsonl(path)


def _load_verdicts(path: Path = VERDICTS_PATH) -> list[dict[str, Any]]:
    return [] if not path.exists() else _read_jsonl(path)


def status(
    pending_path: Path = PENDING_PATH,
    verdicts_path: Path = VERDICTS_PATH,
) -> dict[str, int]:
    pending = _read_jsonl(pending_path)
    verdicts = _load_verdicts(verdicts_path)
    judged = {str(row["pair_id"]) for row in verdicts}
    return {
        "total": len(pending),
        "judged": sum(str(row["pair_id"]) in judged for row in pending),
        "remaining": sum(str(row["pair_id"]) not in judged for row in pending),
    }


def next_pending(
    count: int = 5,
    pending_path: Path = PENDING_PATH,
    verdicts_path: Path = VERDICTS_PATH,
) -> list[dict[str, Any]]:
    if not 1 <= count <= 5:
        raise ValueError("Each judging batch must contain between 1 and 5 pairs.")
    pending = _read_jsonl(pending_path)
    judged = {str(row["pair_id"]) for row in _load_verdicts(verdicts_path)}
    return [
        row for row in pending if str(row["pair_id"]) not in judged
    ][:count]


def search_source(
    query: str,
    *,
    document_id: str | None = None,
    source_path: Path = SOURCE_PATH,
    limit: int = 5,
) -> list[dict[str, Any]]:
    if not query.strip():
        raise ValueError("Search query cannot be empty.")
    terms = re.findall(r"[a-z0-9]+", query.casefold())
    if not terms:
        raise ValueError("Search query must contain letters or numbers.")
    rows = _read_jsonl(source_path)
    scored = []
    for row in rows:
        if document_id and str(row.get("doc_id")) != document_id:
            continue
        text = str(row.get("text") or "")
        title = str(row.get("title") or "")
        combined = f"{title}\n{text}".casefold()
        score = sum(combined.count(term) for term in terms)
        if query.casefold() in combined:
            score += len(terms) * 2
        if score:
            start = text.casefold().find(terms[0])
            if start < 0:
                start = 0
            excerpt_start = max(0, start - 240)
            excerpt = text[excerpt_start : excerpt_start + 800]
            scored.append(
                {
                    "doc_id": row.get("doc_id"),
                    "chunk_id": row.get("chunk_id"),
                    "title": title,
                    "char_start": row.get("char_start", 0) + excerpt_start,
                    "score": score,
                    "excerpt": excerpt,
                }
            )
    scored.sort(key=lambda row: (-int(row["score"]), str(row["chunk_id"])))
    return scored[:limit]


def show_context(
    pair_id: str,
    side: str,
    *,
    pending_path: Path = PENDING_PATH,
    key_path: Path = KEY_PATH,
) -> list[dict[str, Any]]:
    if side not in {"A", "B"}:
        raise ValueError("Side must be A or B.")
    if pair_id not in {str(row["pair_id"]) for row in _read_jsonl(pending_path)}:
        raise ValueError(f"Unknown pair ID: {pair_id}")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    entry = key.get(pair_id)
    if not isinstance(entry, dict):
        raise ValueError(f"Blind key has no context for pair {pair_id}.")
    context = entry.get(f"context_{side.lower()}", [])
    if not isinstance(context, list):
        raise ValueError(f"Context for {pair_id}/{side} is malformed.")
    return context


def cypher_readonly(query: str) -> list[dict[str, Any]]:
    from backend.graph.neo4j_client import Neo4jClient

    with Neo4jClient() as client:
        return client.read_only_query(query)


def _validate_claims(value: Any, label: str) -> list[dict[str, str]]:
    if not isinstance(value, list) or not 3 <= len(value) <= 5:
        raise ValueError(f"{label} must contain 3 to 5 verified claims.")
    claims = []
    for index, claim in enumerate(value, start=1):
        if not isinstance(claim, dict):
            raise ValueError(f"{label} claim {index} must be an object.")
        text = str(claim.get("claim", "")).strip()
        status_value = claim.get("status")
        evidence = str(claim.get("evidence", "")).strip()
        if not text or status_value not in CLAIM_STATUSES or not evidence:
            raise ValueError(
                f"{label} claim {index} needs claim, supported status, and evidence."
            )
        claims.append(
            {"claim": text, "status": str(status_value), "evidence": evidence}
        )
    return claims


def validate_verdict(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Verdict must be a JSON object.")
    aspects = value.get("aspects")
    if not isinstance(aspects, list) or not aspects or not all(
        isinstance(item, str) and item.strip() for item in aspects
    ):
        raise ValueError("Verdict needs a non-empty aspects array.")
    verification = value.get("verification")
    if not isinstance(verification, dict):
        raise ValueError("Verdict needs verification for A and B.")
    normalized_verification = {
        side: _validate_claims(verification.get(side), side)
        for side in ("A", "B")
    }
    criteria = value.get("criteria")
    if not isinstance(criteria, dict) or set(criteria) != set(CRITERIA):
        raise ValueError(f"Criteria must contain exactly: {', '.join(CRITERIA)}.")
    normalized_criteria = {}
    for criterion in CRITERIA:
        item = criteria[criterion]
        if (
            not isinstance(item, dict)
            or item.get("winner") not in WINNERS
            or not str(item.get("reason", "")).strip()
        ):
            raise ValueError(f"Criterion {criterion} needs winner and reason.")
        normalized_criteria[criterion] = {
            "winner": item["winner"],
            "reason": str(item["reason"]).strip(),
        }
    grounding = value.get("grounding")
    if (
        not isinstance(grounding, dict)
        or grounding.get("winner") not in WINNERS
        or not str(grounding.get("reason", "")).strip()
    ):
        raise ValueError("Grounding needs winner and reason.")
    return {
        "aspects": [item.strip() for item in aspects],
        "verification": normalized_verification,
        "criteria": normalized_criteria,
        "grounding": {
            "winner": grounding["winner"],
            "reason": str(grounding["reason"]).strip(),
        },
    }


def record_verdict(
    pair_id: str,
    verdict: dict[str, Any],
    *,
    pending_path: Path = PENDING_PATH,
    verdicts_path: Path = VERDICTS_PATH,
) -> dict[str, str]:
    valid_ids = {str(row["pair_id"]) for row in _read_jsonl(pending_path)}
    if pair_id not in valid_ids:
        raise ValueError(f"Pair ID is not in the pending set: {pair_id}")
    existing = _load_verdicts(verdicts_path)
    if pair_id in {str(row["pair_id"]) for row in existing}:
        raise ValueError(f"Pair {pair_id} already has a verdict.")
    normalized = validate_verdict(verdict)
    verdicts_path.parent.mkdir(parents=True, exist_ok=True)
    with verdicts_path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                {"pair_id": pair_id, **normalized},
                ensure_ascii=False,
            )
            + "\n"
        )
        file.flush()
    return {"pair_id": pair_id, "status": "recorded"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status")
    next_parser = subparsers.add_parser("next_pending")
    next_parser.add_argument("--n", type=int, default=5)
    search_parser = subparsers.add_parser("search_source")
    search_parser.add_argument("query")
    search_parser.add_argument("--doc")
    context_parser = subparsers.add_parser("show_context")
    context_parser.add_argument("pair_id")
    context_parser.add_argument("side", choices=("A", "B"))
    cypher_parser = subparsers.add_parser("cypher_readonly")
    cypher_parser.add_argument("query")
    verdict_parser = subparsers.add_parser("record_verdict")
    verdict_parser.add_argument("pair_id")
    verdict_parser.add_argument("--json", required=True)
    args = parser.parse_args()
    if args.command == "status":
        result = status()
    elif args.command == "next_pending":
        result = next_pending(args.n)
    elif args.command == "search_source":
        result = search_source(args.query, document_id=args.doc)
    elif args.command == "show_context":
        result = show_context(args.pair_id, args.side)
    elif args.command == "cypher_readonly":
        result = cypher_readonly(args.query)
    else:
        result = record_verdict(args.pair_id, json.loads(args.json))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
