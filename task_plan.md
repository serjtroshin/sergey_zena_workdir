# Task Plan: Game 24 Tiny LLM Evaluation

## Goal
Design an extendable evaluation plan for small local LLMs on Game of 24, including dependency updates, model choices, prompting, metrics, and teacher/self-distillation options.

## Phases
- [x] Phase 1: Create planning files
- [x] Phase 2: Research current small model and dependency options
- [x] Phase 3: Write evaluation design
- [x] Phase 4: Deliver summary and next implementation steps

## Key Questions
1. Which tiny models are fast enough on a small Mac laptop but likely nonzero on Game of 24?
2. What should the first evaluation measure: final answer correctness, expression validity, solution diversity, or teacher agreement?
3. How should this stay extendable for future tasks and solvers?

## Decisions Made
- Use the existing local Game 24 checker as the ground-truth evaluator: it is deterministic, exact, and model-agnostic.
- Prefer `Qwen/Qwen2.5-0.5B-Instruct` as the first serious tiny model: small enough for local inference and more likely to have nonzero arithmetic quality than 100M-scale baselines.
- Keep a very small baseline such as `HuggingFaceTB/SmolLM2-135M-Instruct` to measure speed/failure modes.
- Add `transformers` without the `[torch]` extra to avoid changing the pinned macOS PyTorch wheel.
- Add a separate profiling step before task evaluation, using an isolated `profiling/` folder for timing scripts and ignored result artifacts.
- Ignore MPS for LLM inference for now and use CPU by default.

## Errors Encountered
- A real smoke profile for `HuggingFaceTB/SmolLM2-135M-Instruct` was interrupted after more than two minutes because it was still downloading checkpoint files. Resolution: keep profiling separate, add `--local-files-only`, and run full downloads intentionally when ready.
- `Qwen/Qwen2.5-0.5B-Instruct` on MPS reached generation but hit Metal assertion `[MPSTemporaryNDArray initWithDevice:descriptor:] Error: product of dimension sizes > 2**31`, then left Python child processes stuck in `UE` state. Resolution: record CPU baseline, treat MPS for this model as not viable on this macOS/PyTorch combination unless the OS/PyTorch stack changes.

## Status
**Complete** - evaluation design is written in `game24_llm_eval_plan.md`.
