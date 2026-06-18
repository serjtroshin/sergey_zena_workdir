from __future__ import annotations

import unittest

from opd_utils.game24 import Game24Problem
from opd_utils.game24_eval import (
    expression_candidates,
    extract_expression,
    pass_at_k_estimate,
    render_strict_game24_prompt,
    summarize_pass_at_k,
    summarize_eval_rows,
)


class Game24EvalTest(unittest.TestCase):
    def test_expression_candidates_extracts_arithmetic_substrings(self) -> None:
        text = "Answer: (10 - 4) * (13 - 9) = 24"

        self.assertIn("(10 - 4) * (13 - 9)", expression_candidates(text))

    def test_extract_expression_finds_valid_expression_in_prose(self) -> None:
        problem = Game24Problem((4, 9, 10, 13))
        text = "We can use: (10 - 4) * (13 - 9) = 24."

        extracted = extract_expression(problem, text)

        self.assertEqual(extracted.expression, "(10 - 4) * (13 - 9)")
        self.assertTrue(extracted.check.valid)

    def test_extract_expression_reports_wrong_value(self) -> None:
        problem = Game24Problem((4, 9, 10, 13))
        text = "4 + 9 + 10 + 13 = 36"

        extracted = extract_expression(problem, text)

        self.assertEqual(extracted.expression, "4 + 9 + 10 + 13")
        self.assertFalse(extracted.check.valid)
        self.assertEqual(extracted.check.reason, "wrong_value")

    def test_extract_expression_handles_missing_expression(self) -> None:
        problem = Game24Problem((4, 9, 10, 13))

        extracted = extract_expression(problem, "I cannot solve it.")

        self.assertIsNone(extracted.expression)
        self.assertEqual(extracted.check.reason, "no_expression")

    def test_summarize_eval_rows(self) -> None:
        summary = summarize_eval_rows(
            [
                {"valid": True, "expression": "x", "reason": "ok"},
                {"valid": False, "expression": "y", "reason": "wrong_value"},
                {"valid": False, "expression": None, "reason": "no_expression"},
            ]
        )

        self.assertEqual(summary["total"], 3)
        self.assertAlmostEqual(summary["parse_rate"], 2 / 3)
        self.assertAlmostEqual(summary["correct_rate"], 1 / 3)
        self.assertEqual(
            summary["reasons"],
            {"no_expression": 1, "ok": 1, "wrong_value": 1},
        )

    def test_summarize_pass_at_k(self) -> None:
        rows = [
            {"problem_index": 0, "sample_index": 0, "valid": False},
            {"problem_index": 0, "sample_index": 1, "valid": True},
            {"problem_index": 1, "sample_index": 0, "valid": False},
            {"problem_index": 1, "sample_index": 1, "valid": False},
        ]

        summary = summarize_pass_at_k(rows, ks=[1, 2])

        self.assertEqual(summary["num_problems"], 2)
        self.assertEqual(summary["num_samples_per_problem"], 2)
        self.assertEqual(summary["pass@1"], 0.25)
        self.assertEqual(summary["pass@2"], 0.5)

    def test_pass_at_k_estimate(self) -> None:
        self.assertEqual(pass_at_k_estimate(16, 0, 4), 0.0)
        self.assertEqual(pass_at_k_estimate(16, 16, 4), 1.0)
        self.assertAlmostEqual(pass_at_k_estimate(16, 1, 4), 0.25)
        self.assertAlmostEqual(pass_at_k_estimate(16, 2, 4), 0.45)

    def test_render_strict_game24_prompt(self) -> None:
        prompt = render_strict_game24_prompt(Game24Problem((4, 9, 10, 13)))

        self.assertIn("Numbers: 4 9 10 13", prompt)
        self.assertIn("exactly 24", prompt)
        self.assertIn("Return only the expression", prompt)


if __name__ == "__main__":
    unittest.main()
