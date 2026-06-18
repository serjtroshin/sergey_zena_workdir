# Notes: Game 24 Tiny LLM Evaluation

## Sources

### Hugging Face Transformers Installation
- URL: https://huggingface.co/docs/transformers/en/installation
- Key points:
  - Transformers supports Python 3.10+ and PyTorch 2.4+.
  - Installation can be done with uv.
  - For this repo we should add `transformers`, not `transformers[torch]`, because PyTorch is already pinned to the macOS-compatible direct wheel.

### Hugging Face Chat Templates
- URL: https://huggingface.co/docs/transformers/en/chat_templating
- Key points:
  - Chat models are causal LMs that expect model-specific serialized chat formats.
  - Use tokenizer chat templates rather than hand-writing special tokens.

### Qwen2.5-0.5B-Instruct
- URL: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- Key points:
  - Instruction-tuned model in the Qwen2.5 family.
  - 0.5B parameters is small enough to try locally.
  - Likely stronger than very tiny baselines for arithmetic/reasoning.

### SmolLM2-135M-Instruct
- URL: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
- Key points:
  - SmolLM2 family includes 135M, 360M, and 1.7B sizes.
  - Designed for lightweight on-device use.
  - Useful speed baseline; quality on Game 24 may be low.

### TinyLlama-1.1B-Chat-v1.0
- URL: https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0
- Key points:
  - 1.1B chat model.
  - Larger than Qwen2.5-0.5B but still local-feasible on Apple Silicon.

### SmolLM3-3B
- URL: https://huggingface.co/HuggingFaceTB/SmolLM3-3B
- Key points:
  - 3B model designed as a stronger small model.
  - Candidate local teacher, but may be too slow for iterative experiments on a small laptop.

### Tree of Thoughts Game of 24
- URL: https://papers.nips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html
- Key points:
  - Game of 24 is a known reasoning benchmark.
  - The paper reports a large gap between simple chain-of-thought and tree search, making it useful for studying search and multiple correct reasoning paths.
  - Official prompts/code are linked from the paper.

## Synthesized Findings

### Dependency Plan
- Add `transformers>=4.50` and probably `accelerate>=1.0`.
- Do not add `transformers[torch]`, because it can interfere with the existing pinned PyTorch wheel.
- Keep `sentencepiece` out initially unless a selected tokenizer requires it.

### Model Plan
- First student: `Qwen/Qwen2.5-0.5B-Instruct`.
- Speed baseline: `HuggingFaceTB/SmolLM2-135M-Instruct`.
- Optional teacher: `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, or `HuggingFaceTB/SmolLM3-3B`.

### Evaluation Plan
- Start with direct answer generation and exact checker-based scoring.
- Use deterministic generation first to reduce noise.
- Then use sampling to estimate solution diversity and support precision.
- For OPD-style work, log per-token teacher/student likelihoods only after basic generation/evaluation is stable.

### Qwen 0.5B Profiling Result
- Model: `Qwen/Qwen2.5-0.5B-Instruct`.
- CPU profile completed from local cache.
- CPU settings: `device=cpu`, `dtype=float32`, `max_new_tokens=64`, deterministic decoding.
- CPU timing: `load_seconds=4.23`, `first_token_latency_seconds=0.16`, `decode_seconds=4.65`, `tokens_per_second=13.77`.
- MPS is available in PyTorch, but this model failed during generation on macOS 13.2 MPS.
- MPS failure: Metal assertion `product of dimension sizes > 2**31`; process became stuck in uninterruptible `UE` state.
- Practical decision: do not use Qwen 0.5B on MPS in this environment; CPU is usable for small batches, or we need a different model/runtime/OS version.
