from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROMPTS = {
    "short": "Write a one sentence description of the Game of 24.",
    "game24": (
        "Use each number exactly once to make 24.\n"
        "Numbers: 4 9 10 13\n"
        "Answer with a single arithmetic expression. Do not explain."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile local text-generation inference for small LLMs."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Hugging Face model id or local model path.",
    )
    parser.add_argument(
        "--prompt",
        choices=sorted(PROMPTS),
        default="game24",
        help="Built-in prompt to use.",
    )
    parser.add_argument(
        "--custom-prompt",
        default=None,
        help="Override the built-in prompt with custom text.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cpu"),
        default="cpu",
        help="Device to use. CPU is the default because MPS is unstable for some LLMs on macOS 13.",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
        help="Torch dtype. auto uses float16 on MPS and float32 on CPU.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code from the model repository.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only use files already present in the Hugging Face cache.",
    )
    parser.add_argument(
        "--output",
        default="profiling/results/inference_profiles.jsonl",
        help="JSONL output path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mps_built = bool(torch.backends.mps.is_built())
    mps_available = bool(torch.backends.mps.is_available())
    device = choose_device(args.device, torch)
    dtype = choose_dtype(args.dtype, device, torch)
    mps_isin_workaround = install_mps_isin_workaround(device, torch)
    prompt = args.custom_prompt if args.custom_prompt is not None else PROMPTS[args.prompt]

    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    model.to(device)
    model.eval()
    load_seconds = time.perf_counter() - load_started
    model_parameter_device = str(next(model.parameters()).device)

    input_text = render_input_text(tokenizer, prompt)
    inputs = tokenizer(input_text, return_tensors="pt").to(device)
    mps_position_ids_workaround = add_mps_position_ids_workaround(inputs, device)
    input_device = str(inputs["input_ids"].device)

    # Warm up kernels/caches separately so the recorded decode is more useful.
    with torch.inference_mode():
        _ = model.generate(**inputs, max_new_tokens=1, do_sample=False)
        synchronize(device, torch)

    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if args.temperature > 0:
        generation_kwargs["temperature"] = args.temperature

    first_token_started = time.perf_counter()
    with torch.inference_mode():
        first_token = model.generate(**inputs, max_new_tokens=1, do_sample=False)
        synchronize(device, torch)
    first_token_latency_seconds = time.perf_counter() - first_token_started

    decode_started = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generation_kwargs)
        synchronize(device, torch)
    decode_seconds = time.perf_counter() - decode_started

    input_tokens = int(inputs["input_ids"].shape[-1])
    output_tokens = int(output_ids.shape[-1])
    generated_tokens = max(0, output_tokens - input_tokens)
    generated_ids = output_ids[0, input_tokens:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "prompt_name": args.prompt if args.custom_prompt is None else "custom",
        "prompt": prompt,
        "requested_device": args.device,
        "selected_device": device,
        "mps_built": mps_built,
        "mps_available": mps_available,
        "mps_isin_workaround": mps_isin_workaround,
        "mps_position_ids_workaround": mps_position_ids_workaround,
        "model_parameter_device": model_parameter_device,
        "input_device": input_device,
        "dtype": str(dtype).replace("torch.", ""),
        "load_seconds": load_seconds,
        "first_token_latency_seconds": first_token_latency_seconds,
        "decode_seconds": decode_seconds,
        "input_tokens": input_tokens,
        "generated_tokens": generated_tokens,
        "tokens_per_second": safe_div(generated_tokens, decode_seconds),
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "generated_text": generated_text,
    }
    write_jsonl(Path(args.output), row)
    print(json.dumps(row, indent=2))


def choose_device(requested: str, torch_module: Any) -> str:
    if requested != "auto":
        return requested
    if torch_module.backends.mps.is_available():
        return "mps"
    return "cpu"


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


def render_input_text(tokenizer: Any, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def synchronize(device: str, torch_module: Any) -> None:
    if device == "mps":
        torch_module.mps.synchronize()
    elif device == "cuda":
        torch_module.cuda.synchronize()


def install_mps_isin_workaround(device: str, torch_module: Any) -> bool:
    """Work around integer torch.isin on MPS for macOS versions before 14.

    Transformers calls torch.isin on special-token LongTensors during generate.
    On macOS 13 MPS, that op only supports floating types. The tensors involved
    are tiny, so moving just this op to CPU is low overhead and keeps the model
    forward pass on MPS.
    """

    if device != "mps":
        return False

    original_isin = torch_module.isin

    def isin_with_mps_integer_fallback(
        elements: Any,
        test_elements: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        elements_is_mps_integer = (
            hasattr(elements, "device")
            and elements.device.type == "mps"
            and not torch_module.is_floating_point(elements)
        )
        test_is_mps_integer = (
            hasattr(test_elements, "device")
            and test_elements.device.type == "mps"
            and not torch_module.is_floating_point(test_elements)
        )
        if elements_is_mps_integer or test_is_mps_integer:
            output_device = elements.device if hasattr(elements, "device") else test_elements.device
            result = original_isin(
                elements.cpu() if hasattr(elements, "cpu") else elements,
                test_elements.cpu() if hasattr(test_elements, "cpu") else test_elements,
                *args,
                **kwargs,
            )
            return result.to(output_device)
        return original_isin(elements, test_elements, *args, **kwargs)

    torch_module.isin = isin_with_mps_integer_fallback
    return True


def add_mps_position_ids_workaround(inputs: Any, device: str) -> bool:
    """Precompute position IDs on CPU to avoid int64 cumsum on macOS 13.2 MPS."""

    if device != "mps" or "attention_mask" not in inputs or "position_ids" in inputs:
        return False
    attention_mask = inputs["attention_mask"].cpu()
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)
    inputs["position_ids"] = position_ids.to(device)
    return True


def safe_div(numerator: int | float, denominator: int | float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def write_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
