#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

/Users/istar/.local/bin/uv run python scripts/02_eval_game24_passk.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --device cpu \
  --source builtin \
  --limit 5 \
  --samples 16 \
  --pass-ks 1,2,4,8,16 \
  --temperature 0.8 \
  --top-p 0.95 \
  --max-new-tokens 64 \
  --local-files-only \
  --exp-dir outputs/game24_qwen_0_5b_pass16
