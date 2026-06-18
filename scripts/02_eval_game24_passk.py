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
    summarize_pass_at_k,
)


BUILTIN_PROBLEMS = (
    Game24Problem((4, 9, 10, 13)),
    Game24Problem((1, 1, 2, 10)),
    Game24Problem((2, 3, 4, 5)),
    Game24Problem((1, 5, 5, 5)),
    Game24Problem((3, 3, 8, 8)),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample a local LLM multiple times and report OpenAI-style "
            "unbiased Game 24 pass@k."
        )
    )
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
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--pass-ks", default="1,2,4,8,16")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--exp-dir",
        default="outputs/game24_qwen_0_5b_pass16",
        help=(
            "Experiment directory. Writes results.jsonl, evaluation.jsonl, "
            "and evaluation_summary.json inside this directory."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    dtype = choose_dtype(args.dtype, args.device, torch)
    problems = load_problems(args.source, args.split, args.limit)
    pass_ks = parse_pass_ks(args.pass_ks, args.samples)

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

    exp_dir = Path(args.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    results_path = exp_dir / "results.jsonl"
    evaluation_path = exp_dir / "evaluation.jsonl"
    summary_path = exp_dir / "evaluation_summary.json"
    rows: list[dict[str, object]] = []

    with results_path.open("w", encoding="utf-8") as results_handle, evaluation_path.open(
        "w", encoding="utf-8"
    ) as evaluation_handle:
        for problem_index, problem in enumerate(problems):
            prompt = render_strict_game24_prompt(problem)
            input_text = render_input_text(tokenizer, prompt)
            inputs = tokenizer(input_text, return_tensors="pt").to(args.device)

            for sample_index in range(args.samples):
                sample_seed = args.seed + problem_index * args.samples + sample_index
                torch.manual_seed(sample_seed)

                generation_kwargs = {
                    "max_new_tokens": args.max_new_tokens,
                    "do_sample": True,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "pad_token_id": tokenizer.eos_token_id,
                }

                started = time.perf_counter()
                with torch.inference_mode():
                    output_ids = model.generate(**inputs, **generation_kwargs)
                latency_seconds = time.perf_counter() - started

                input_tokens = int(inputs["input_ids"].shape[-1])
                generated_ids = output_ids[0, input_tokens:]
                generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                extracted = extract_expression(problem, generated_text)

                result_row = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "model": args.model,
                    "problem_index": problem_index,
                    "sample_index": sample_index,
                    "sample_seed": sample_seed,
                    "numbers": list(problem.numbers),
                    "target": problem.target,
                    "prompt": prompt,
                    "generated_text": generated_text,
                    "latency_seconds": latency_seconds,
                    "load_seconds": load_seconds if problem_index == 0 and sample_index == 0 else 0.0,
                    "input_tokens": input_tokens,
                    "generated_tokens": int(generated_ids.shape[-1]),
                    "device": args.device,
                    "dtype": str(dtype).replace("torch.", ""),
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_new_tokens": args.max_new_tokens,
                }
                evaluation_row = {
                    **result_row,
                    "expression": extracted.expression,
                    "candidates": list(extracted.candidates),
                    "valid": extracted.check.valid,
                    "reason": extracted.check.reason,
                    "check": check_result_to_dict(extracted.check),
                }
                rows.append(evaluation_row)
                results_handle.write(json.dumps(result_row) + "\n")
                evaluation_handle.write(json.dumps(evaluation_row) + "\n")
                results_handle.flush()
                evaluation_handle.flush()

            problem_hits = sum(
                bool(row["valid"])
                for row in rows
                if int(row["problem_index"]) == problem_index
            )
            print(
                f"{problem_index + 1}/{len(problems)} {problem.numbers}: "
                f"{problem_hits}/{args.samples} valid"
            )

    summary = summarize_eval_rows(rows)
    pass_summary = summarize_pass_at_k(rows, pass_ks)
    final_summary = {
        **summary,
        **pass_summary,
        "model": args.model,
        "source": args.source,
        "split": args.split,
        "limit": args.limit,
        "samples": args.samples,
        "pass_ks": list(pass_ks),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "device": args.device,
        "dtype": str(dtype).replace("torch.", ""),
        "results_path": str(results_path),
        "evaluation_path": str(evaluation_path),
    }
    summary_path.write_text(json.dumps(final_summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final_summary, indent=2))
    print_percentage_summary(final_summary, pass_ks)
    print(f"Wrote {results_path}")
    print(f"Wrote {evaluation_path}")
    print(f"Wrote {summary_path}")


def parse_pass_ks(raw: str, samples: int) -> tuple[int, ...]:
    ks = sorted({int(piece.strip()) for piece in raw.split(",") if piece.strip()})
    return tuple(k for k in ks if 0 < k <= samples)


def print_percentage_summary(summary: dict[str, object], pass_ks: tuple[int, ...]) -> None:
    print("Percentages:")
    for key in ("parse_rate", "correct_rate"):
        value = float(summary[key])
        print(f"  {key}: {value * 100:.2f}%")
    for k in pass_ks:
        key = f"pass@{k}"
        if key in summary:
            value = float(summary[key])
            print(f"  {key}: {value * 100:.2f}%")


def load_problems(source: str, split: str, limit: int) -> tuple[Game24Problem, ...]:
    if source == "builtin":
        return BUILTIN_PROBLEMS[:limit]

    rows = load_nlile_24_game(split=split)
    problems = [row.problem for row in rows if row.solvable]
    return tuple(problems[:limit])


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
