import unittest

import torch

from opd_utils.multimodal import (
    MAX_STEPS,
    NUM_PROMPTS,
    START_ID,
    VOCAB_SIZE,
    MultimodalPolicy,
    build_rollout_contexts,
    evaluate_model,
    forward_kl_loss,
    mode_a_fraction,
    reverse_kl_loss,
    rollout_policy,
    sample_teacher_sequences,
    support_matches,
    support_precision,
    teacher_logits_for_sequences,
    teacher_mode_sequences,
    train_multimodal,
)


class MultimodalExerciseTests(unittest.TestCase):
    def test_teacher_mode_sequences_are_expected(self) -> None:
        prompts = torch.tensor([0, 1, 3])
        mode_a, mode_b = teacher_mode_sequences(prompts)

        torch.testing.assert_close(
            mode_a,
            torch.tensor(
                [
                    [0, 1, 0, 1],
                    [1, 2, 1, 2],
                    [3, 4, 3, 4],
                ]
            ),
        )
        torch.testing.assert_close(
            mode_b,
            torch.tensor(
                [
                    [2, 3, 2, 3],
                    [3, 4, 3, 4],
                    [5, 6, 5, 6],
                ]
            ),
        )

    def test_sample_teacher_sequences_respects_extreme_probabilities(self) -> None:
        prompts = torch.arange(NUM_PROMPTS)
        mode_a, mode_b = teacher_mode_sequences(prompts)

        tokens_a, ids_a = sample_teacher_sequences(prompts, p_mode_a=1.0)
        tokens_b, ids_b = sample_teacher_sequences(prompts, p_mode_a=0.0)

        torch.testing.assert_close(tokens_a, mode_a)
        torch.testing.assert_close(tokens_b, mode_b)
        torch.testing.assert_close(ids_a, torch.zeros_like(prompts))
        torch.testing.assert_close(ids_b, torch.ones_like(prompts))

    def test_support_matches_detects_hybrids(self) -> None:
        prompts = torch.tensor([0, 0, 1])
        mode_a, mode_b = teacher_mode_sequences(prompts)
        hybrid = torch.stack([mode_a[0], mode_b[1], torch.tensor([1, 4, 1, 4])], dim=0)

        matches = support_matches(prompts, hybrid)
        torch.testing.assert_close(
            matches,
            torch.tensor(
                [
                    [True, False],
                    [False, True],
                    [False, False],
                ]
            ),
        )

    def test_build_rollout_contexts_shifts_tokens(self) -> None:
        prompts = torch.tensor([2, 3])
        tokens = torch.tensor([[2, 3, 2, 3], [5, 6, 5, 6]])
        prompts_ctx, prev_ctx, steps_ctx = build_rollout_contexts(prompts, tokens)

        torch.testing.assert_close(prompts_ctx, torch.tensor([[2, 2, 2, 2], [3, 3, 3, 3]]))
        torch.testing.assert_close(prev_ctx[:, 0], torch.tensor([START_ID, START_ID]))
        torch.testing.assert_close(prev_ctx[:, 1:], tokens[:, :-1])
        torch.testing.assert_close(steps_ctx, torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]))

    def test_teacher_logits_follow_prefix_consistency(self) -> None:
        prompts = torch.tensor([0, 0, 0])
        tokens = torch.tensor(
            [
                [0, 1, 0, 1],
                [2, 3, 2, 3],
                [0, 3, 0, 3],
            ]
        )
        logp = teacher_logits_for_sequences(prompts, tokens, smoothing=0.0)
        probs = logp.exp()

        self.assertAlmostEqual(probs[0, 0, 0].item(), 0.5, places=6)
        self.assertAlmostEqual(probs[0, 0, 2].item(), 0.5, places=6)
        self.assertAlmostEqual(probs[0, 1, 1].item(), 1.0, places=6)
        self.assertAlmostEqual(probs[1, 1, 3].item(), 1.0, places=6)
        self.assertAlmostEqual(probs[2, 2].sum().item(), 1.0, places=6)
        self.assertTrue(torch.allclose(probs[2, 2], torch.full((VOCAB_SIZE,), 1.0 / VOCAB_SIZE)))

    def test_policy_can_ignore_previous_token(self) -> None:
        torch.manual_seed(0)
        model = MultimodalPolicy(use_prev_token=False)

        prompt_ids = torch.tensor([1, 1])
        prev_tokens = torch.tensor([0, 7])
        step_ids = torch.tensor([2, 2])
        logits = model(prompt_ids, prev_tokens, step_ids)

        torch.testing.assert_close(logits[0], logits[1])

    def test_rollout_policy_produces_valid_tokens(self) -> None:
        torch.manual_seed(0)
        model = MultimodalPolicy(use_prev_token=False)
        prompts = torch.arange(NUM_PROMPTS)
        tokens = rollout_policy(model, prompts, temperature=1.0)

        self.assertEqual(tokens.shape, (NUM_PROMPTS, MAX_STEPS))
        self.assertTrue(((0 <= tokens) & (tokens < VOCAB_SIZE)).all().item())

    def test_forward_and_reverse_losses_are_finite(self) -> None:
        torch.manual_seed(0)
        model = MultimodalPolicy(use_prev_token=False)
        prompts = torch.arange(NUM_PROMPTS)

        self.assertTrue(torch.isfinite(forward_kl_loss(model, prompts)))
        self.assertTrue(torch.isfinite(reverse_kl_loss(model, prompts)))

    def test_support_metrics_match_expected_values(self) -> None:
        prompts = torch.tensor([0, 0, 1, 1])
        tokens = torch.tensor(
            [
                [0, 1, 0, 1],
                [2, 3, 2, 3],
                [1, 2, 1, 2],
                [1, 4, 1, 4],
            ]
        )

        self.assertAlmostEqual(support_precision(prompts, tokens), 0.75, places=6)
        self.assertAlmostEqual(mode_a_fraction(prompts, tokens), 2.0 / 3.0, places=6)

    def test_evaluate_model_returns_expected_metrics(self) -> None:
        torch.manual_seed(0)
        model = MultimodalPolicy(use_prev_token=False)
        metrics = evaluate_model(model, n=32)

        self.assertEqual(
            set(metrics),
            {
                "sample_support_precision",
                "sample_mode_a_fraction",
                "greedy_support_precision",
                "greedy_mode_a_fraction",
            },
        )
        for value in metrics.values():
            self.assertTrue(0.0 <= value <= 1.0)

    def test_train_multimodal_returns_logs(self) -> None:
        model, logs = train_multimodal(method="forward_kl", use_prev_token=False, steps=50, batch_size=32, seed=123)

        self.assertIsInstance(model, MultimodalPolicy)
        self.assertGreaterEqual(len(logs), 3)
        self.assertEqual(logs[0]["step"], 0)
        self.assertEqual(logs[-1]["step"], 50)
        self.assertEqual(logs[-1]["method"], "forward_kl")
        self.assertFalse(logs[-1]["use_prev_token"])
        self.assertIn("sample_support_precision", logs[-1])


if __name__ == "__main__":
    unittest.main()
