# Scripts

Run these in order for the local Game 24 LLM workflow.

Reusable bash commands live in [runs/](runs/).

## 00: Profile Inference

Check whether a candidate model is practical on this machine.

```bash
/Users/istar/.local/bin/uv run python scripts/00_profile_inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt game24 \
  --device cpu \
  --max-new-tokens 64 \
  --local-files-only
```

## 01: Evaluate Game 24

Run checker-backed Game 24 evaluation.

```bash
/Users/istar/.local/bin/uv run python scripts/01_eval_game24_llm.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --device cpu \
  --source builtin \
  --limit 5 \
  --max-new-tokens 64 \
  --local-files-only \
  --output outputs/game24_qwen_0_5b_eval.jsonl
```

## 02: Evaluate Game 24 Pass@K

Sample multiple completions per problem and report OpenAI-style unbiased pass@k.

```bash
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
```

This writes:

- `outputs/game24_qwen_0_5b_pass16/results.jsonl`
- `outputs/game24_qwen_0_5b_pass16/evaluation.jsonl`
- `outputs/game24_qwen_0_5b_pass16/evaluation_summary.json`
