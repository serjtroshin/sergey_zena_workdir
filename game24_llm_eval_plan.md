# Game 24 Tiny LLM Evaluation Plan

## Objective
Evaluate tiny local LLMs on Game of 24 with a checker-backed metric suite, then use that infrastructure for OPD/self-distillation experiments where many different expressions can be correct for the same prompt.

## Constraints
- Must run locally on a small Mac laptop.
- Inference should be quick enough for iterative experiments.
- Use CPU for now; MPS is available but unstable for Qwen 0.5B generation in this environment.
- The first model should have nonzero task quality, even if low.
- A larger local teacher is allowed only if latency remains usable.
- The code should stay task- and solver-extensible.

## Dependencies
- Add `transformers>=4.50`.
- Add `accelerate>=1.0` if model loading/device placement benefits from it.
- Do not install `transformers[torch]`; PyTorch is already pinned to a macOS-compatible wheel.
- Keep `datasets` for `nlile/24-game`.

## First Model Matrix
- Primary student: `Qwen/Qwen2.5-0.5B-Instruct`.
- Fast baseline: `HuggingFaceTB/SmolLM2-135M-Instruct`.
- Optional stronger local teacher: `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, or `HuggingFaceTB/SmolLM3-3B`.

Profiling update:

- `Qwen/Qwen2.5-0.5B-Instruct` works on CPU at about 13.8 generated tokens/second for the first cached run.
- The same model is not currently viable on MPS in this macOS 13.2/PyTorch 2.8 setup due a Metal assertion during generation.
- Treat CPU as the default LLM inference path until the OS/PyTorch stack changes.

## Prompting
Use a short answer-only prompt first:

```text
Use each number exactly once to make 24.
Numbers: 4 9 10 13
Answer with a single arithmetic expression. Do not explain.
```

Then test a few-shot variant with 2-4 examples from the training split.

## Evaluation Metrics
- `parse_rate`: fraction of generations from which we can extract an expression.
- `valid_syntax_rate`: fraction accepted by the safe AST parser.
- `number_usage_rate`: fraction using exactly the prompt numbers once.
- `correct_rate`: fraction where the checker returns `valid=True`.
- `unique_correct_solutions`: number of distinct normalized valid expressions per prompt across samples.
- `solution_entropy`: diversity proxy over valid expressions for each prompt.
- `latency_seconds_per_prompt`: wall-clock speed.
- `tokens_per_second`: rough throughput if easy to record.

## Experiment Stages
0. Profile candidate model inference in a separate folder before task evaluation.
1. Load 50-100 solvable prompts from `nlile/24-game`.
2. Run deterministic decoding with `temperature=0`, `max_new_tokens=64`.
3. Run sampled decoding with `temperature in {0.7, 1.0}` and `num_samples=8`.
4. Compare tiny models on correctness, diversity, and latency.
5. Add a teacher pass only after the direct evaluation loop is stable.

## Profiling First
Create an isolated profiling area:

```text
profiling/
  profile_inference.py
  README.md
  results/              # ignored
```

Profile each candidate model before integrating it into Game 24 evaluation:

- `load_seconds`
- `first_token_latency_seconds`
- `decode_seconds`
- `generated_tokens`
- `tokens_per_second`
- `device` (`cpu` by default; use `mps` only for explicit experiments)
- `dtype`
- `max_memory_note` if easy to observe manually

Use one fixed short prompt and one Game 24-style prompt. Keep generation settings small:

```text
max_new_tokens=64
temperature=0.0
do_sample=False
```

Decision rule:

- Keep as student candidate if one 64-token generation is comfortably interactive.
- Keep as teacher candidate only if batched or repeated generation is still tolerable.
- Drop or postpone any model that causes memory pressure, very slow startup, or repeated MPS fallback issues.

## OPD/Self-Distillation Direction
- Start with self-distillation: sample multiple candidate outputs from the same model, keep checker-valid expressions as positive support.
- Teacher option: use a larger local model to generate candidate rationales/expressions, then filter with the checker.
- Avoid treating one reference solution as the only label; the checker defines correctness, and multiple valid expressions should remain valid targets.

## Code Architecture
- `profiling/profile_inference.py`: isolated timing harness for model candidates.
- `profiling/results/*.jsonl`: local timing outputs, ignored by git.
- `opd_utils.llm_inference`: model/tokenizer loading and generation wrapper.
- `opd_utils.game24_eval`: prompt creation, expression extraction, checker metrics.
- `opd_utils.game24_data`: dataset loading and validation, already started.
- `scripts/eval_game24_llm.py`: CLI entry point that writes JSONL logs.
- `notebooks/game24_llm_eval.ipynb`: optional exploration notebook after CLI works.

## Logging
Write one JSONL row per generated sample:

```json
{
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "prompt_id": 0,
  "numbers": [4, 9, 10, 13],
  "decode": {"temperature": 0.0, "max_new_tokens": 64},
  "raw_text": "...",
  "expression": "(10-4)*(13-9)",
  "check": {"valid": true, "reason": "ok", "value": "24"},
  "latency_seconds": 0.42
}
```

## Implementation Order
1. Add dependencies and create `profiling/profile_inference.py`.
2. Profile candidate models locally and choose student/teacher candidates.
3. Add expression extraction and evaluation metrics.
4. Add CLI that evaluates one model on a small prompt subset.
5. Add tests with fake model outputs, not real model downloads.
6. Run a first local benchmark on 20 prompts before scaling up.
