from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opd_utils.game24 import Game24Problem
from opd_utils.game24_data import load_nlile_24_game
from opd_utils.game24_eval import (
    check_result_to_dict,
    extract_expression,
    render_strict_game24_prompt,
    summarize_eval_rows,
)


BUILTIN_PROBLEMS = (
    Game24Problem((4, 9, 10, 13)),
    Game24Problem((1, 1, 2, 10)),
    Game24Problem((2, 3, 4, 5)),
    Game24Problem((1, 5, 5, 5)),
    Game24Problem((3, 3, 8, 8)),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a local LLM on Game 24.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
    )
    parser.add_argument("--source", choices=("builtin", "hf"), default="builtin")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--output",
        default="outputs/game24_qwen_0_5b_eval.jsonl",
        help="JSONL output path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    dtype = choose_dtype(args.dtype, args.device, torch)
    problems = load_problems(args.source, args.split, args.limit)

    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    model.to(args.device)
    model.eval()
    load_seconds = time.perf_counter() - load_started

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    with output_path.open("w", encoding="utf-8") as handle:
        for problem_index, problem in enumerate(problems):
            prompt = render_prompt(problem)
            input_text = render_input_text(tokenizer, prompt)
            inputs = tokenizer(input_text, return_tensors="pt").to(args.device)

            generation_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": args.temperature > 0,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if args.temperature > 0:
                generation_kwargs["temperature"] = args.temperature

            started = time.perf_counter()
            with torch.inference_mode():
                output_ids = model.generate(**inputs, **generation_kwargs)
            latency_seconds = time.perf_counter() - started

            input_tokens = int(inputs["input_ids"].shape[-1])
            generated_ids = output_ids[0, input_tokens:]
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            extracted = extract_expression(problem, generated_text)
            check = check_result_to_dict(extracted.check)

            row = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": args.model,
                "problem_index": problem_index,
                "numbers": list(problem.numbers),
                "target": problem.target,
                "prompt": prompt,
                "generated_text": generated_text,
                "expression": extracted.expression,
                "candidates": list(extracted.candidates),
                "valid": extracted.check.valid,
                "reason": extracted.check.reason,
                "check": check,
                "latency_seconds": latency_seconds,
                "load_seconds": load_seconds if problem_index == 0 else 0.0,
                "input_tokens": input_tokens,
                "generated_tokens": int(generated_ids.shape[-1]),
                "device": args.device,
                "dtype": str(dtype).replace("torch.", ""),
                "temperature": args.temperature,
                "max_new_tokens": args.max_new_tokens,
            }
            rows.append(row)
            handle.write(json.dumps(row) + "\n")
            handle.flush()

            print(
                f"{problem_index + 1}/{len(problems)} "
                f"{problem.numbers}: {row['reason']} expression={row['expression']!r}"
            )

    summary = summarize_eval_rows(rows)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {output_path}")


def load_problems(source: str, split: str, limit: int) -> tuple[Game24Problem, ...]:
    if source == "builtin":
        return BUILTIN_PROBLEMS[:limit]

    rows = load_nlile_24_game(split=split)
    problems = [row.problem for row in rows if row.solvable]
    return tuple(problems[:limit])


def render_prompt(problem: Game24Problem) -> str:
    return render_strict_game24_prompt(problem)


def render_input_text(tokenizer: Any, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def choose_dtype(requested: str, device: str, torch_module: Any) -> Any:
    if requested == "float32":
        return torch_module.float32
    if requested == "float16":
        return torch_module.float16
    if requested == "bfloat16":
        return torch_module.bfloat16
    if device == "mps":
        return torch_module.float16
    return torch_module.float32


if __name__ == "__main__":
    main()
