# LLM Inference Profiling

This folder is for measuring whether candidate local LLMs are practical before
they are wired into the Game 24 evaluator.

Generated result files go in `profiling/results/`, which is ignored by git.

## Quick Start

```bash
/Users/istar/.local/bin/uv sync
/Users/istar/.local/bin/uv run python scripts/00_profile_inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt game24 \
  --device cpu \
  --max-new-tokens 64
```

Fast baseline:

```bash
/Users/istar/.local/bin/uv run python scripts/00_profile_inference.py \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --prompt game24 \
  --device cpu \
  --max-new-tokens 64
```

If a model is already downloaded and you want to avoid network access:

```bash
/Users/istar/.local/bin/uv run python scripts/00_profile_inference.py \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --prompt game24 \
  --device cpu \
  --local-files-only
```

## Metrics

Each run writes one JSONL row with:

- `load_seconds`
- `first_token_latency_seconds`
- `decode_seconds`
- `generated_tokens`
- `tokens_per_second`
- `device`
- `mps_built`
- `mps_available`
- `model_parameter_device`
- `input_device`
- `dtype`
- `prompt_name`
- `generated_text`

Use this before adding a model to the task evaluator. If a model is slow or
unstable here, it will be worse inside OPD/evaluation loops.

CPU is the default for now. MPS is available in this environment, but Qwen 0.5B
hit a Metal assertion during generation on macOS 13.2.

If you explicitly test Apple GPU usage later, check that:

- `mps_available` is `true`
- `selected_device` is `"mps"`
- `model_parameter_device` starts with `"mps"`
- `input_device` starts with `"mps"`
