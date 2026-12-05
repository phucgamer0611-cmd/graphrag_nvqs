"""Load a reproducible subset of podcast episode JSON files."""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import config
from data.src.tokens import count_tokens


def load_episodes(
    source_dir: Path = config.RAW_DATA_DIR,
    episodes: int = config.DEFAULT_EPISODES,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    if episodes < 1:
        raise ValueError("episodes must be at least one.")
    files = sorted(source_dir.glob("*.json"), key=lambda path: path.name.casefold())
    if not files:
        raise FileNotFoundError(f"No podcast JSON files found in {source_dir}.")
    if episodes > len(files):
        raise ValueError(f"Requested {episodes} episodes, but only {len(files)} are available.")
    if seed is not None:
        files = sorted(random.Random(seed).sample(files, episodes), key=lambda path: path.name.casefold())
    else:
        files = files[:episodes]

    documents = []
    for path in files:
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read podcast JSON {path}: {error}") from error
        title = record.get("episode")
        text = record.get("text")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"Podcast JSON needs a non-empty episode title: {path}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Podcast JSON needs non-empty transcript text: {path}")
        match = re.search(r"(?i)ep[-_ ]?(\d+)", path.stem)
        doc_id = f"ep_{int(match.group(1)):03d}" if match else f"ep_{len(documents) + 1:03d}"
        documents.append(
            {
                "doc_id": doc_id,
                "title": title.strip(),
                "text": text,
                "n_chars": len(text),
                "n_tokens": count_tokens(text),
                "source_file": path.name,
            }
        )
    return documents


def write_documents(documents: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load podcast episode JSON files.")
    parser.add_argument("--episodes", type=int, default=config.DEFAULT_EPISODES)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    documents = load_episodes(episodes=args.episodes, seed=args.seed)
    output = config.PROCESSED_DIR / "documents.jsonl"
    write_documents(documents, output)
    total_tokens = sum(document["n_tokens"] for document in documents)
    print(f"Loaded {len(documents)} episodes, {total_tokens} tokens, into {output}.")


if __name__ == "__main__":
    main()
