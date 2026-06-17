from __future__ import annotations

import unittest

from opd_utils.game24_data import Game24DatasetRow, row_from_hf_record, validate_dataset_rows


class Game24DataTest(unittest.TestCase):
    def test_row_from_hf_record_normalizes_solutions(self) -> None:
        row = row_from_hf_record(
            {
                "numbers": [1, 1, 2, 10],
                "solutions": ["(10+2)×(1+1)", "(10+1+1)×2=24"],
                "solvable": True,
                "amt": 2,
            }
        )

        self.assertEqual(row.problem.numbers, (1, 1, 2, 10))
        self.assertEqual(row.solutions, ("(10+2)*(1+1)", "(10+1+1)*2"))
        self.assertTrue(row.solvable)
        self.assertEqual(row.metadata, {"amt": 2})

    def test_validate_dataset_rows_returns_invalid_solutions(self) -> None:
        rows = [
            row_from_hf_record(
                {
                    "numbers": [1, 1, 2, 10],
                    "solutions": ["(10+2)×(1+1)", "1+1+2+10"],
                    "solvable": True,
                }
            )
        ]

        failures = validate_dataset_rows(rows)

        self.assertEqual(len(failures), 1)
        row_index, solution, result = failures[0]
        self.assertEqual(row_index, 0)
        self.assertEqual(solution, "1+1+2+10")
        self.assertEqual(result.reason, "wrong_value")

    def test_validate_dataset_rows_respects_limit(self) -> None:
        rows: list[Game24DatasetRow] = [
            row_from_hf_record(
                {
                    "numbers": [1, 1, 2, 10],
                    "solutions": ["1+1+2+10"],
                    "solvable": True,
                }
            ),
            row_from_hf_record(
                {
                    "numbers": [4, 9, 10, 13],
                    "solutions": ["4+9+10+13"],
                    "solvable": True,
                }
            ),
        ]

        failures = validate_dataset_rows(rows, limit=1)

        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0][0], 0)


if __name__ == "__main__":
    unittest.main()

