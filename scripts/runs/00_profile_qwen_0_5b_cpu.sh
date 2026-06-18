#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

/Users/istar/.local/bin/uv run python scripts/00_profile_inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt game24 \
  --device cpu \
  --max-new-tokens 64 \
  --local-files-only \
  --output profiling/results/qwen_0_5b_profiles.jsonl
