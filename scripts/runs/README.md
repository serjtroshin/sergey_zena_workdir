# Reproducible Runs

This folder contains bash scripts for reproducing local experiments.

Run from the repo root or directly from this folder; each script changes into
the repo root before executing.

## Available Runs

```bash
bash scripts/runs/00_profile_qwen_0_5b_cpu.sh
bash scripts/runs/01_eval_qwen_0_5b_game24_builtin.sh
bash scripts/runs/02_pass16_qwen_0_5b_game24_builtin.sh
```

The pass@16 run writes:

```text
outputs/game24_qwen_0_5b_pass16/results.jsonl
outputs/game24_qwen_0_5b_pass16/evaluation.jsonl
outputs/game24_qwen_0_5b_pass16/evaluation_summary.json
```
