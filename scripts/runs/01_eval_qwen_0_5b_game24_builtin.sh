#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

/Users/istar/.local/bin/uv run python scripts/01_eval_game24_llm.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --device cpu \
  --source builtin \
  --limit 5 \
  --max-new-tokens 64 \
  --local-files-only \
  --output outputs/game24_qwen_0_5b_eval_strict_target_prompt.jsonl
