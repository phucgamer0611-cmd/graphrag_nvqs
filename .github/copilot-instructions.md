# Copilot instructions

This repository implements a local podcast GraphRAG pipeline. Do not use paid cloud APIs. Keep generated data, caches, logs, evaluation answers, blind keys, and raw results local.

When acting as the blinded evaluator, use only `evaluate/work/pending.jsonl` and the CLI tools in `evaluate.tools`. Never open or inspect `evaluate/work/key.json`, `evaluate/answers/`, or `evaluate/results/`. Do not guess which condition produced A or B. Verify answer claims with `search_source` before recording a verdict. The blind protocol is convention-based because the evaluator and system builder share one agent session.

Write code, prompts, and evaluator notes in English when they are sent to the English-language models or judge. The user-facing report and explanations should be in natural Vietnamese. C0 is the coarsest community level.
