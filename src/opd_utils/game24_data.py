from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .game24 import DATASET_NAME, CheckResult, Game24Problem, check_expression, normalize_expression


@dataclass(frozen=True)
class Game24DatasetRow:
    """Normalized row from the nlile/24-game Hugging Face dataset."""

    problem: Game24Problem
    solutions: tuple[str, ...]
    solvable: bool
    metadata: dict[str, Any]


def row_from_hf_record(record: dict[str, Any]) -> Game24DatasetRow:
    """Convert one Hugging Face dataset record into a typed local row."""

    problem = Game24Problem(tuple(record["numbers"]))
    raw_solutions = record.get("solutions") or ()
    solutions = tuple(normalize_expression(solution) for solution in raw_solutions)
    metadata = {
        key: record[key]
        for key in ("amt", "solved_rate", "mean_time", "std_time")
        if key in record
    }
    return Game24DatasetRow(
        problem=problem,
        solutions=solutions,
        solvable=bool(record.get("solvable", bool(solutions))),
        metadata=metadata,
    )


def load_nlile_24_game(split: str = "train") -> list[Game24DatasetRow]:
    """Load the nlile/24-game dataset from Hugging Face.

    The import is lazy so the pure Game of 24 checker can be used without
    importing Hugging Face datasets.
    """

    from datasets import load_dataset

    dataset = load_dataset(DATASET_NAME, split=split)
    return [row_from_hf_record(dict(record)) for record in dataset]


def validate_dataset_rows(
    rows: Iterable[Game24DatasetRow],
    limit: int | None = None,
) -> list[tuple[int, str, CheckResult]]:
    """Return dataset solutions that fail the local checker."""

    failures: list[tuple[int, str, CheckResult]] = []
    for row_index, row in enumerate(rows):
        if limit is not None and row_index >= limit:
            break
        for solution in row.solutions:
            result = check_expression(row.problem, solution)
            if not result.valid:
                failures.append((row_index, solution, result))
    return failures

