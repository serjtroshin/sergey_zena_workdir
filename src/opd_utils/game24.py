from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Any


DEFAULT_TARGET = 24
DATASET_NAME = "nlile/24-game"


@dataclass(frozen=True)
class Game24Problem:
    """A single Game of 24 instance."""

    numbers: tuple[int, int, int, int]
    target: int = DEFAULT_TARGET

    def __post_init__(self) -> None:
        if len(self.numbers) != 4:
            raise ValueError("Game24Problem requires exactly four numbers")
        object.__setattr__(self, "numbers", tuple(int(n) for n in self.numbers))


@dataclass(frozen=True)
class CheckResult:
    """Result returned by the Game of 24 expression checker."""

    valid: bool
    reason: str
    value: Fraction | None = None
    used_numbers: tuple[int, ...] = ()
    normalized_expression: str = ""


class UnsafeExpressionError(ValueError):
    """Raised internally when an expression uses unsupported syntax."""


class DivisionByZeroExpressionError(ZeroDivisionError):
    """Raised internally when the candidate expression divides by zero."""


def normalize_expression(expression: str) -> str:
    """Normalize common Game of 24 expression formats to Python syntax."""

    normalized = expression.strip()
    normalized = normalized.replace("×", "*")
    normalized = normalized.replace("÷", "/")
    normalized = normalized.replace("−", "-")
    if "=" in normalized:
        normalized = normalized.split("=", 1)[0].strip()
    return normalized


def check_expression(problem: Game24Problem, expression: str) -> CheckResult:
    """Check whether an expression is a valid solution for a Game of 24 problem.

    The checker is intentionally strict:
    - only integer literals from the prompt may be used
    - every prompt number must be used exactly once, including duplicates
    - only parentheses, unary +/- and binary +, -, *, / are allowed
    - the final value must exactly equal the target using rational arithmetic
    """

    normalized = normalize_expression(expression)
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError:
        return CheckResult(False, "parse_error", normalized_expression=normalized)

    used_numbers: list[int] = []
    try:
        value = _eval_node(tree.body, used_numbers)
    except DivisionByZeroExpressionError:
        return CheckResult(False, "division_by_zero", normalized_expression=normalized)
    except UnsafeExpressionError:
        return CheckResult(False, "unsafe_syntax", normalized_expression=normalized)

    used_tuple = tuple(used_numbers)
    if Counter(used_tuple) != Counter(problem.numbers):
        return CheckResult(
            False,
            "wrong_numbers",
            value=value,
            used_numbers=used_tuple,
            normalized_expression=normalized,
        )

    if value != Fraction(problem.target):
        return CheckResult(
            False,
            "wrong_value",
            value=value,
            used_numbers=used_tuple,
            normalized_expression=normalized,
        )

    return CheckResult(
        True,
        "ok",
        value=value,
        used_numbers=used_tuple,
        normalized_expression=normalized,
    )


def solve_game24(
    problem: Game24Problem,
    max_solutions: int | None = None,
) -> tuple[str, ...]:
    """Enumerate valid expressions for a Game of 24 problem.

    This is a small exact solver intended for dataset validation and baselines.
    It recursively combines pairs of intermediate values with +, -, *, and /.
    """

    if max_solutions is not None and max_solutions <= 0:
        return ()

    solutions: list[str] = []
    seen: set[str] = set()
    initial = tuple((Fraction(n), str(n)) for n in problem.numbers)

    def rec(items: tuple[tuple[Fraction, str], ...]) -> bool:
        if len(items) == 1:
            value, expr = items[0]
            if value == Fraction(problem.target) and expr not in seen:
                seen.add(expr)
                solutions.append(expr)
                return max_solutions is not None and len(solutions) >= max_solutions
            return False

        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                left = items[i]
                right = items[j]
                rest = tuple(item for k, item in enumerate(items) if k not in (i, j))
                for combined in _combine_pair(left, right):
                    if rec(rest + (combined,)):
                        return True
        return False

    rec(initial)
    return tuple(solutions)


def is_solvable(problem: Game24Problem) -> bool:
    """Return whether at least one valid expression exists."""

    return bool(solve_game24(problem, max_solutions=1))


def render_game24_prompt(problem: Game24Problem, style: str = "expression_only") -> str:
    """Render a Game of 24 problem as a model prompt."""

    numbers = " ".join(str(n) for n in problem.numbers)
    if style == "expression_only":
        return (
            f"Use each number exactly once to make {problem.target}.\n"
            f"Numbers: {numbers}\n"
            "Answer with a single arithmetic expression."
        )
    if style == "tot":
        return (
            f"Input: {numbers}\n"
            f"Output an equation that evaluates to {problem.target}."
        )
    raise ValueError(f"Unknown Game24 prompt style: {style!r}")


def _eval_node(node: ast.AST, used_numbers: list[int]) -> Fraction:
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, used_numbers)
        right = _eval_node(node.right, used_numbers)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise DivisionByZeroExpressionError
            return left / right
        raise UnsafeExpressionError

    if isinstance(node, ast.UnaryOp):
        value = _eval_node(node.operand, used_numbers)
        if isinstance(node.op, ast.UAdd):
            return value
        if isinstance(node.op, ast.USub):
            return -value
        raise UnsafeExpressionError

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, int):
            raise UnsafeExpressionError
        used_numbers.append(value)
        return Fraction(value)

    raise UnsafeExpressionError


def _combine_pair(
    left: tuple[Fraction, str],
    right: tuple[Fraction, str],
) -> tuple[tuple[Fraction, str], ...]:
    left_value, left_expr = left
    right_value, right_expr = right
    combined: list[tuple[Fraction, str]] = [
        (left_value + right_value, f"({left_expr}+{right_expr})"),
        (left_value * right_value, f"({left_expr}*{right_expr})"),
        (left_value - right_value, f"({left_expr}-{right_expr})"),
        (right_value - left_value, f"({right_expr}-{left_expr})"),
    ]
    if right_value != 0:
        combined.append((left_value / right_value, f"({left_expr}/{right_expr})"))
    if left_value != 0:
        combined.append((right_value / left_value, f"({right_expr}/{left_expr})"))
    return tuple(combined)

