import unittest

import torch

from opd_utils import (
    MAX_STEPS,
    NUM_PROMPTS,
    START_ID,
    TinyPolicy,
    all_greedy_sequences,
    build_contexts,
    exact_match,
    gkd_loss_on_sequences,
    pg_loss_on_student_rollouts,
    rollout_policy,
    rollout_teacher,
    teacher_target_tokens,
    toy_teacher_logits,
    train_toy,
)


class FixedTeacherModel(TinyPolicy):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        prompt_ids: torch.Tensor,
        prev_tokens: torch.Tensor,
        step_ids: torch.Tensor,
    ) -> torch.Tensor:
        return toy_teacher_logits(prompt_ids, prev_tokens, step_ids)


class ToyExerciseTests(unittest.TestCase):
    def test_teacher_target_tokens_follow_rule(self) -> None:
        prompt_ids = torch.tensor([[0, 1, 2], [4, 4, 4]])
        prev_tokens = torch.tensor([[5, 0, 1], [5, 4, 0]])
        step_ids = torch.tensor([[0, 1, 2], [0, 1, 2]])

        expected = torch.tensor([[0, 1, 2], [4, 0, 1]])
        actual = teacher_target_tokens(prompt_ids, prev_tokens, step_ids)
        torch.testing.assert_close(actual, expected)

    def test_rollout_teacher_sequences_are_deterministic(self) -> None:
        prompts = torch.arange(NUM_PROMPTS)
        expected = torch.tensor(
            [
                [0, 1, 2, 3],
                [1, 2, 3, 4],
                [2, 3, 4, 0],
                [3, 4, 0, 1],
                [4, 0, 1, 2],
            ]
        )
        actual = rollout_teacher(prompts)
        self.assertEqual(actual.shape, (NUM_PROMPTS, MAX_STEPS))
        torch.testing.assert_close(actual, expected)

    def test_build_contexts_shifts_previous_tokens(self) -> None:
        prompts = torch.tensor([2, 4])
        tokens = torch.tensor([[2, 3, 4, 0], [4, 0, 1, 2]])
        prompt_ctx, prev_ctx, step_ctx = build_contexts(prompts, tokens)

        torch.testing.assert_close(prompt_ctx, torch.tensor([[2, 2, 2, 2], [4, 4, 4, 4]]))
        torch.testing.assert_close(prev_ctx[:, 0], torch.tensor([START_ID, START_ID]))
        torch.testing.assert_close(prev_ctx[:, 1:], tokens[:, :-1])
        torch.testing.assert_close(
            step_ctx,
            torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]),
        )

    def test_teacher_model_has_zero_gkd_loss_on_teacher_sequences(self) -> None:
        prompts = torch.arange(NUM_PROMPTS)
        teacher_tokens = rollout_teacher(prompts)
        model = FixedTeacherModel()

        loss = gkd_loss_on_sequences(model, prompts, teacher_tokens, beta=0.0)
        self.assertLess(loss.item(), 1e-6)

    def test_rollout_policy_and_pg_loss_are_finite(self) -> None:
        torch.manual_seed(0)
        model = TinyPolicy()
        prompts = torch.arange(NUM_PROMPTS)

        sampled = rollout_policy(model, prompts, temperature=0.8)
        self.assertEqual(sampled.shape, (NUM_PROMPTS, MAX_STEPS))
        loss = pg_loss_on_student_rollouts(model, prompts, temperature=0.8)
        self.assertTrue(torch.isfinite(loss))

    def test_train_toy_returns_logs_and_can_learn(self) -> None:
        model, logs = train_toy(method="gkd", steps=50, batch_size=32, seed=123)

        self.assertGreaterEqual(len(logs), 3)
        self.assertEqual(logs[0]["step"], 0)
        self.assertEqual(logs[-1]["step"], 50)
        self.assertIn("exact_match", logs[-1])
        self.assertIn("rollout_kl", logs[-1])
        self.assertGreaterEqual(exact_match(model), 0.2)

    def test_all_greedy_sequences_shapes_match(self) -> None:
        model = TinyPolicy()
        student, teacher = all_greedy_sequences(model)
        self.assertEqual(student.shape, (NUM_PROMPTS, MAX_STEPS))
        self.assertEqual(teacher.shape, (NUM_PROMPTS, MAX_STEPS))


if __name__ == "__main__":
    unittest.main()
