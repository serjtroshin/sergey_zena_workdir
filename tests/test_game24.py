from __future__ import annotations

import unittest
from fractions import Fraction

from opd_utils.game24 import (
    Game24Problem,
    check_expression,
    is_solvable,
    render_game24_prompt,
    solve_game24,
)


class Game24CheckerTest(unittest.TestCase):
    def test_accepts_valid_expression(self) -> None:
        problem = Game24Problem((4, 9, 10, 13))

        result = check_expression(problem, "(10-4)*(13-9)")

        self.assertTrue(result.valid)
        self.assertEqual(result.reason, "ok")
        self.assertEqual(result.value, Fraction(24))
        self.assertEqual(result.used_numbers, (10, 4, 13, 9))

    def test_accepts_dataset_style_unicode_operators(self) -> None:
        problem = Game24Problem((4, 9, 10, 13))

        result = check_expression(problem, "(10−4)×(13−9)=24")

        self.assertTrue(result.valid)
        self.assertEqual(result.normalized_expression, "(10-4)*(13-9)")

    def test_handles_duplicate_prompt_numbers(self) -> None:
        problem = Game24Problem((1, 1, 2, 10))

        self.assertTrue(check_expression(problem, "(10+2)*(1+1)").valid)
        self.assertEqual(
            check_expression(problem, "(10+2)*(1+2)").reason,
            "wrong_numbers",
        )

    def test_uses_exact_fraction_arithmetic(self) -> None:
        problem = Game24Problem((1, 1, 2, 12))

        result = check_expression(problem, "12/(1-1/2)")

        self.assertTrue(result.valid)
        self.assertEqual(result.value, Fraction(24))

    def test_rejects_wrong_value(self) -> None:
        problem = Game24Problem((1, 1, 2, 10))

        result = check_expression(problem, "1+1+2+10")

        self.assertFalse(result.valid)
        self.assertEqual(result.reason, "wrong_value")

    def test_rejects_unsafe_syntax(self) -> None:
        problem = Game24Problem((1, 2, 3, 4))

        for expression in [
            "__import__('os').system('ls')",
            "abs(24)",
            "x + 1",
            "[1, 2, 3, 4]",
            "2**3*3",
            "1.5 + 2 + 3 + 17.5",
        ]:
            with self.subTest(expression=expression):
                self.assertEqual(
                    check_expression(problem, expression).reason,
                    "unsafe_syntax",
                )

    def test_rejects_division_by_zero(self) -> None:
        problem = Game24Problem((1, 1, 2, 10))

        result = check_expression(problem, "10/(1-1)+2")

        self.assertFalse(result.valid)
        self.assertEqual(result.reason, "division_by_zero")

    def test_rejects_wrong_number_count(self) -> None:
        with self.assertRaises(ValueError):
            Game24Problem((1, 2, 3))


class Game24SolverTest(unittest.TestCase):
    def test_solver_finds_valid_solutions(self) -> None:
        problem = Game24Problem((4, 9, 10, 13))

        solutions = solve_game24(problem, max_solutions=5)

        self.assertGreater(len(solutions), 0)
        for solution in solutions:
            with self.subTest(solution=solution):
                self.assertTrue(check_expression(problem, solution).valid)

    def test_solver_respects_max_solutions(self) -> None:
        problem = Game24Problem((1, 1, 2, 10))

        solutions = solve_game24(problem, max_solutions=1)

        self.assertEqual(len(solutions), 1)

    def test_is_solvable(self) -> None:
        self.assertTrue(is_solvable(Game24Problem((4, 9, 10, 13))))
        self.assertFalse(is_solvable(Game24Problem((1, 1, 1, 1))))

    def test_prompt_rendering(self) -> None:
        problem = Game24Problem((4, 9, 10, 13))

        prompt = render_game24_prompt(problem)

        self.assertIn("24", prompt)
        self.assertIn("4 9 10 13", prompt)
        self.assertIn("single arithmetic expression", prompt)


if __name__ == "__main__":
    unittest.main()

