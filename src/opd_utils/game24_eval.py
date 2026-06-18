from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import comb
from typing import Iterable

from .game24 import CheckResult, Game24Problem, check_expression, normalize_expression


EXPRESSION_CHARS = re.compile(r"[0-9+\-*/().×÷−\s]+")


@dataclass(frozen=True)
class ExtractedExpression:
    """Best expression candidate extracted from a model response."""

    expression: str | None
    check: CheckResult
    candidates: tuple[str, ...]


def render_strict_game24_prompt(problem: Game24Problem) -> str:
    """Render an expression-only Game 24 prompt for small local LLMs."""

    numbers = " ".join(str(n) for n in problem.numbers)
    return (
        "Game of 24.\n"
        f"Numbers: {numbers}\n"
        "Output the arithmetic expression immediately.\n"
        "Use each number exactly once.\n"
        "The expression must evaluate to exactly 24.\n"
        "Do not use any thinking, explanation, words, Markdown, or equation text.\n"
        "Return only the expression."
    )


def extract_expression(problem: Game24Problem, text: str) -> ExtractedExpression:
    """Extract and check the best arithmetic expression from model text.

    The model may return prose, equations, Markdown math, or multiple attempts.
    This function scans arithmetic-looking substrings and returns the first
    checker-valid expression. If none is valid, it returns the candidate with
    the most relevant checker failure so metrics can distinguish parse errors,
    wrong numbers, and wrong values.
    """

    candidates = expression_candidates(text)
    best_expression: str | None = None
    best_result = CheckResult(False, "no_expression")

    for candidate in candidates:
        result = check_expression(problem, candidate)
        if result.valid:
            return ExtractedExpression(candidate, result, candidates)
        if _is_more_informative(result, best_result):
            best_expression = candidate
            best_result = result

    return ExtractedExpression(best_expression, best_result, candidates)


def expression_candidates(text: str) -> tuple[str, ...]:
    """Return arithmetic-looking candidate expressions from raw model text."""

    seen: set[str] = set()
    candidates: list[str] = []

    for raw_line in text.splitlines():
        for piece in _line_pieces(raw_line):
            for match in EXPRESSION_CHARS.finditer(piece):
                candidate = _clean_candidate(match.group(0))
                if _looks_like_expression(candidate) and candidate not in seen:
                    seen.add(candidate)
                    candidates.append(candidate)

    return tuple(candidates)


def summarize_eval_rows(rows: Iterable[dict[str, object]]) -> dict[str, object]:
    """Summarize JSONL-style evaluation rows."""

    rows = list(rows)
    total = len(rows)
    valid = sum(bool(row["valid"]) for row in rows)
    extracted = sum(row["expression"] is not None for row in rows)
    reasons = Counter(str(row["reason"]) for row in rows)
    return {
        "total": total,
        "parse_rate": extracted / total if total else 0.0,
        "correct_rate": valid / total if total else 0.0,
        "reasons": dict(sorted(reasons.items())),
    }


def summarize_pass_at_k(
    rows: Iterable[dict[str, object]],
    ks: Iterable[int],
) -> dict[str, object]:
    """Summarize OpenAI-style unbiased pass@k from per-sample rows.

    Rows must contain `problem_index`, `sample_index`, and `valid`. For each
    problem with n samples and c correct samples:

        pass@k = 1 - comb(n - c, k) / comb(n, k)

    This estimates the probability that at least one solution is correct when
    drawing k samples without replacement from the n generated samples. The
    reported pass@k is the mean across problems.
    """

    grouped: dict[int, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(int(row["problem_index"]), []).append(row)

    for problem_rows in grouped.values():
        problem_rows.sort(key=lambda row: int(row["sample_index"]))

    summary: dict[str, object] = {
        "num_problems": len(grouped),
        "num_samples_per_problem": max(
            (len(problem_rows) for problem_rows in grouped.values()),
            default=0,
        ),
    }
    for k in ks:
        if k <= 0:
            continue
        estimates = []
        for problem_rows in grouped.values():
            n = len(problem_rows)
            c = sum(bool(row["valid"]) for row in problem_rows)
            estimates.append(pass_at_k_estimate(n, c, k))
        summary[f"pass@{k}"] = sum(estimates) / len(estimates) if estimates else 0.0
    return summary


def pass_at_k_estimate(num_samples: int, num_correct: int, k: int) -> float:
    """OpenAI/Codex unbiased pass@k estimator for one problem."""

    if k <= 0 or num_samples <= 0:
        return 0.0
    if k > num_samples:
        raise ValueError("k must be <= num_samples")
    if num_correct < 0 or num_correct > num_samples:
        raise ValueError("num_correct must be in [0, num_samples]")
    if num_correct == 0:
        return 0.0
    if num_samples - num_correct < k:
        return 1.0
    return 1.0 - comb(num_samples - num_correct, k) / comb(num_samples, k)


def check_result_to_dict(result: CheckResult) -> dict[str, object]:
    """Convert a CheckResult to JSON-serializable values."""

    return {
        "valid": result.valid,
        "reason": result.reason,
        "value": fraction_to_string(result.value),
        "used_numbers": list(result.used_numbers),
        "normalized_expression": result.normalized_expression,
    }


def fraction_to_string(value: Fraction | None) -> str | None:
    if value is None:
        return None
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _line_pieces(line: str) -> tuple[str, ...]:
    stripped = line.strip()
    if not stripped:
        return ()

    pieces = [stripped]
    if ":" in stripped:
        pieces.append(stripped.split(":", 1)[1])
    if "=" in stripped:
        pieces.append(stripped.split("=", 1)[0])
    return tuple(pieces)


def _clean_candidate(candidate: str) -> str:
    cleaned = normalize_expression(candidate)
    cleaned = cleaned.strip()
    cleaned = cleaned.strip(" .,:;`$\\")
    cleaned = cleaned.replace("\\(", "(").replace("\\)", ")")
    return cleaned.strip()


def _looks_like_expression(candidate: str) -> bool:
    if len(candidate) < 3:
        return False
    if not any(char.isdigit() for char in candidate):
        return False
    if not any(operator in candidate for operator in ("+", "-", "*", "/")):
        return False
    return True


def _is_more_informative(result: CheckResult, best: CheckResult) -> bool:
    priority = {
        "ok": 6,
        "wrong_value": 5,
        "wrong_numbers": 4,
        "division_by_zero": 3,
        "unsafe_syntax": 2,
        "parse_error": 1,
        "no_expression": 0,
    }
    return priority.get(result.reason, 0) > priority.get(best.reason, 0)
