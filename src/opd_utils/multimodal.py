"""Multimodal toy exercise for comparing forward and reverse KL.

This module is designed to make mode collapse visible.

Setup:
- The teacher is a 50/50 mixture over two valid full sequences per prompt.
- The default student is intentionally misspecified: it can see the prompt and
  timestep, but it ignores the previous token. That means it cannot represent a
  consistent branch choice across the whole sequence.

What to look for:
- Forward KL (`KL(T || S)`) tends to be mode-covering. In this toy, that pushes
  the student toward token-wise marginals and can create hybrid sequences that
  were never valid teacher samples.
- Reverse KL (`KL(S || T)`) tends to be mode-seeking. In this toy, that pushes
  the student toward committing to one teacher mode and avoiding hybrids.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import masked_gjs_loss

NUM_PROMPTS = 4
VOCAB_SIZE = 8
MAX_STEPS = 4
START_ID = VOCAB_SIZE


class MultimodalPolicy(nn.Module):
    """Tiny autoregressive student for the multimodal exercise.

    Args:
        d_model: Embedding size for prompt, previous token, and step.
        hidden: Hidden size of the MLP head.
        use_prev_token:
            If `False`, the policy is intentionally misspecified: it ignores the
            previous token and therefore cannot keep track of which teacher mode
            it started following. This is the interesting setting for studying
            mode collapse.
            If `True`, the previous token is used and the student becomes much
            more expressive.

    Inputs:
        prompt_ids: LongTensor `[B]` or `[B, T]`.
        prev_tokens: LongTensor with the same shape as `prompt_ids`.
        step_ids: LongTensor with the same shape as `prompt_ids`.

    Returns:
        FloatTensor `[..., VOCAB_SIZE]` of next-token logits.
    """

    def __init__(self, d_model: int = 32, hidden: int = 64, use_prev_token: bool = False):
        super().__init__()
        self.use_prev_token = use_prev_token
        self.prompt_emb = nn.Embedding(NUM_PROMPTS, d_model)
        self.prev_emb = nn.Embedding(VOCAB_SIZE + 1, d_model)
        self.step_emb = nn.Embedding(MAX_STEPS, d_model)
        self.net = nn.Sequential(
            nn.Linear(3 * d_model, hidden),
            nn.Tanh(),
            nn.Linear(hidden, VOCAB_SIZE),
        )

    def forward(
        self,
        prompt_ids: torch.Tensor,
        prev_tokens: torch.Tensor,
        step_ids: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_prev_token:
            prev_tokens = torch.full_like(prev_tokens, START_ID)

        hidden = torch.cat(
            [
                self.prompt_emb(prompt_ids),
                self.prev_emb(prev_tokens),
                self.step_emb(step_ids),
            ],
            dim=-1,
        )
        return self.net(hidden)


def teacher_mode_sequences(prompt_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the teacher's two valid sequences for each prompt.

    For prompt `p`, the modes are:
    - mode A: `[p, p+1, p, p+1] mod VOCAB_SIZE`
    - mode B: `[p+2, p+3, p+2, p+3] mod VOCAB_SIZE`

    Args:
        prompt_ids: LongTensor `[B]` of prompt IDs in `[0, NUM_PROMPTS)`.

    Returns:
        A pair `(mode_a, mode_b)`, each a LongTensor `[B, MAX_STEPS]`.

    Exercise checks:
    - Verify that each prompt has exactly two modes.
    - Verify that mode A and mode B are distinct for every prompt.
    """
    base = prompt_ids % VOCAB_SIZE
    mode_a = torch.stack(
        [
            base,
            (base + 1) % VOCAB_SIZE,
            base,
            (base + 1) % VOCAB_SIZE,
        ],
        dim=-1,
    )
    mode_b = torch.stack(
        [
            (base + 2) % VOCAB_SIZE,
            (base + 3) % VOCAB_SIZE,
            (base + 2) % VOCAB_SIZE,
            (base + 3) % VOCAB_SIZE,
        ],
        dim=-1,
    )
    return mode_a, mode_b


def sample_teacher_sequences(
    prompt_ids: torch.Tensor,
    p_mode_a: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample full teacher sequences from the two-mode mixture.

    Args:
        prompt_ids: LongTensor `[B]`.
        p_mode_a: Probability of drawing mode A. Must lie in `[0, 1]`.

    Returns:
        `(tokens, mode_ids)` where:
        - `tokens` is LongTensor `[B, MAX_STEPS]`
        - `mode_ids` is LongTensor `[B]` with `0` for mode A and `1` for mode B

    Exercise checks:
    - With `p_mode_a=1.0`, every sampled sequence should be mode A.
    - With `p_mode_a=0.0`, every sampled sequence should be mode B.
    """
    if not 0.0 <= p_mode_a <= 1.0:
        raise ValueError(f"p_mode_a must be in [0, 1], got {p_mode_a}")

    mode_a, mode_b = teacher_mode_sequences(prompt_ids)
    choose_a = torch.rand(prompt_ids.shape[0], device=prompt_ids.device) < p_mode_a
    tokens = torch.where(choose_a[:, None], mode_a, mode_b)
    mode_ids = torch.where(choose_a, torch.zeros_like(prompt_ids), torch.ones_like(prompt_ids))
    return tokens, mode_ids


def support_matches(prompt_ids: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Check whether each sequence exactly matches teacher mode A or B.

    Args:
        prompt_ids: LongTensor `[B]`.
        tokens: LongTensor `[B, MAX_STEPS]`.

    Returns:
        BoolTensor `[B, 2]` where `[..., 0]` means "matches mode A exactly" and
        `[..., 1]` means "matches mode B exactly".

    Exercise checks:
    - Teacher samples should always match exactly one mode.
    - Hybrid sequences should match neither mode.
    """
    mode_a, mode_b = teacher_mode_sequences(prompt_ids)
    is_a = tokens.eq(mode_a).all(dim=-1)
    is_b = tokens.eq(mode_b).all(dim=-1)
    return torch.stack([is_a, is_b], dim=-1)


def build_rollout_contexts(prompt_ids: torch.Tensor, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert full sequences into autoregressive training contexts.

    For a sequence `y = [y_0, y_1, ..., y_{T-1}]`, this constructs:
    - `prompts[b, t] = prompt_ids[b]`
    - `prev_tokens[b, 0] = START_ID`
    - `prev_tokens[b, t] = y_{t-1}` for `t > 0`
    - `step_ids[b, t] = t`

    Args:
        prompt_ids: LongTensor `[B]`.
        tokens: LongTensor `[B, MAX_STEPS]`.

    Returns:
        `(prompts, prev_tokens, step_ids)`, each of shape `[B, MAX_STEPS]`.

    Exercise checks:
    - The first previous token is always `START_ID`.
    - Later previous tokens are the sequence shifted right by one step.
    """
    batch_size, steps = tokens.shape
    prev_tokens = torch.cat(
        [
            torch.full((batch_size, 1), START_ID, dtype=torch.long, device=tokens.device),
            tokens[:, :-1],
        ],
        dim=1,
    )
    prompts = prompt_ids[:, None].expand(batch_size, steps)
    step_ids = torch.arange(steps, dtype=torch.long, device=tokens.device)[None, :].expand(batch_size, steps)
    return prompts, prev_tokens, step_ids


def teacher_logits_for_sequences(
    prompt_ids: torch.Tensor,
    tokens: torch.Tensor,
    smoothing: float = 1e-4,
) -> torch.Tensor:
    """Compute teacher next-token logits along the prefixes of `tokens`.

    The teacher is a mixture over two full sequences. At step `t`, the teacher
    distribution is defined by the teacher modes that are still consistent with
    the prefix `tokens[:, :t]`.

    Behavior:
    - If both modes are still consistent, the next-token distribution is a 50/50
      mixture over their next tokens.
    - If only one mode is still consistent, the next-token distribution is
      deterministic on that mode's next token.
    - If no mode is consistent, the function falls back to a uniform
      distribution. This makes reverse-KL training on off-support student
      prefixes numerically well-defined.
    - Finally, `smoothing` is applied as a probability floor so every token has
      non-zero mass.

    Args:
        prompt_ids: LongTensor `[B]`.
        tokens: LongTensor `[B, MAX_STEPS]`. The prefixes of these sequences are
            used to decide which teacher modes remain active.
        smoothing: Small positive floor added to every token probability.
            Must satisfy `0 <= smoothing < 1 / VOCAB_SIZE`.

    Returns:
        FloatTensor `[B, MAX_STEPS, VOCAB_SIZE]` of log-probabilities.

    Exercise checks:
    - At `t = 0`, every row should place half the mass on each mode's first
      token.
    - After a prefix that exactly matches mode A, the next-token distribution
      should collapse onto mode A's next token.
    - After an off-support prefix, the distribution should become uniform (up to
      smoothing).
    """
    if not 0.0 <= smoothing < 1.0 / VOCAB_SIZE:
        raise ValueError(f"smoothing must be in [0, {1.0 / VOCAB_SIZE}), got {smoothing}")

    mode_a, mode_b = teacher_mode_sequences(prompt_ids)
    batch_size, steps = tokens.shape
    probs = torch.empty(batch_size, steps, VOCAB_SIZE, dtype=torch.float32, device=tokens.device)
    active_a = torch.ones(batch_size, dtype=torch.bool, device=tokens.device)
    active_b = torch.ones(batch_size, dtype=torch.bool, device=tokens.device)

    for step in range(steps):
        step_probs = torch.zeros(batch_size, VOCAB_SIZE, dtype=torch.float32, device=tokens.device)

        for batch in range(batch_size):
            next_candidates: list[int] = []
            if active_a[batch]:
                next_candidates.append(int(mode_a[batch, step].item()))
            if active_b[batch]:
                next_candidates.append(int(mode_b[batch, step].item()))

            if not next_candidates:
                step_probs[batch].fill_(1.0 / VOCAB_SIZE)
            else:
                weight = 1.0 / len(next_candidates)
                for token_id in next_candidates:
                    step_probs[batch, token_id] += weight

        step_probs = step_probs * (1.0 - smoothing * VOCAB_SIZE) + smoothing
        probs[:, step] = step_probs

        active_a = active_a & tokens[:, step].eq(mode_a[:, step])
        active_b = active_b & tokens[:, step].eq(mode_b[:, step])

    return probs.log()


@torch.no_grad()
def rollout_policy(
    model: MultimodalPolicy,
    prompt_ids: torch.Tensor,
    temperature: float = 1.0,
    max_steps: int = MAX_STEPS,
) -> torch.Tensor:
    """Roll out the student policy autoregressively.

    Args:
        model: Student policy.
        prompt_ids: LongTensor `[B]`.
        temperature:
            If `<= 0`, decode greedily.
            Otherwise, sample from `softmax(logits / temperature)`.
        max_steps: Number of decoding steps.

    Returns:
        LongTensor `[B, max_steps]` of generated token IDs.
    """
    batch_size = prompt_ids.shape[0]
    prev = torch.full((batch_size,), START_ID, dtype=torch.long, device=prompt_ids.device)
    tokens = []

    for step in range(max_steps):
        step_ids = torch.full((batch_size,), step, dtype=torch.long, device=prompt_ids.device)
        logits = model(prompt_ids, prev, step_ids)
        if temperature <= 0:
            token = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            token = torch.multinomial(probs, num_samples=1).squeeze(-1)
        tokens.append(token)
        prev = token

    return torch.stack(tokens, dim=1)


def forward_kl_loss(
    model: MultimodalPolicy,
    prompt_ids: torch.Tensor,
    p_mode_a: float = 0.5,
) -> torch.Tensor:
    """Forward-KL distillation on teacher-sampled sequences.

    This is the mode-covering objective in the exercise.

    Procedure:
    1. Sample full teacher sequences.
    2. Evaluate the student on the contexts induced by those teacher samples.
    3. Compute `KL(T || S)` token-wise via `masked_gjs_loss(..., beta=0.0)`.

    Args:
        model: Student policy.
        prompt_ids: LongTensor `[B]`.
        p_mode_a: Teacher probability of selecting mode A.

    Returns:
        Scalar forward-KL loss.
    """
    with torch.no_grad():
        teacher_tokens, _ = sample_teacher_sequences(prompt_ids, p_mode_a=p_mode_a)

    prompts, prev_tokens, step_ids = build_rollout_contexts(prompt_ids, teacher_tokens)
    student_logits = model(prompts, prev_tokens, step_ids)
    with torch.no_grad():
        teacher_logits = teacher_logits_for_sequences(prompt_ids, teacher_tokens)
    labels_as_mask = torch.zeros_like(teacher_tokens)
    return masked_gjs_loss(student_logits, teacher_logits, labels_as_mask, beta=0.0)


def reverse_kl_loss(
    model: MultimodalPolicy,
    prompt_ids: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Reverse-KL distillation on student-sampled sequences.

    This is the mode-seeking objective in the exercise.

    Procedure:
    1. Sample full sequences from the student.
    2. Evaluate both student and teacher on the contexts induced by those
       student samples.
    3. Compute `KL(S || T)` token-wise via `masked_gjs_loss(..., beta=1.0)`.

    Args:
        model: Student policy.
        prompt_ids: LongTensor `[B]`.
        temperature: Sampling temperature for student rollouts.

    Returns:
        Scalar reverse-KL loss.
    """
    with torch.no_grad():
        student_tokens = rollout_policy(model, prompt_ids, temperature=temperature)

    prompts, prev_tokens, step_ids = build_rollout_contexts(prompt_ids, student_tokens)
    student_logits = model(prompts, prev_tokens, step_ids)
    with torch.no_grad():
        teacher_logits = teacher_logits_for_sequences(prompt_ids, student_tokens)
    labels_as_mask = torch.zeros_like(student_tokens)
    return masked_gjs_loss(student_logits, teacher_logits, labels_as_mask, beta=1.0)


@torch.no_grad()
def support_precision(prompt_ids: torch.Tensor, tokens: torch.Tensor) -> float:
    """Return the fraction of sequences that lie exactly on teacher support.

    A sequence is "on support" if it matches mode A or mode B exactly.
    High support precision means the student avoids hybrid sequences.
    """
    matches = support_matches(prompt_ids, tokens)
    return matches.any(dim=-1).float().mean().item()


@torch.no_grad()
def mode_a_fraction(prompt_ids: torch.Tensor, tokens: torch.Tensor) -> float:
    """Return the fraction of on-support sequences that choose mode A.

    Interpretation:
    - Around `0.5`: both modes are being covered.
    - Near `0.0` or `1.0`: the student is collapsing to one branch.

    If no sequence is on support, this returns `0.5` as a neutral sentinel.
    """
    matches = support_matches(prompt_ids, tokens)
    on_support = matches.any(dim=-1)
    if not on_support.any():
        return 0.5
    return matches[on_support, 0].float().mean().item()


@torch.no_grad()
def evaluate_model(
    model: MultimodalPolicy,
    n: int = 256,
    temperature: float = 1.0,
) -> dict[str, float]:
    """Evaluate the student on sampling and greedy decoding metrics.

    Returned metrics:
    - `sample_support_precision`: fraction of sampled sequences on teacher support
    - `sample_mode_a_fraction`: fraction of on-support sampled sequences in mode A
    - `greedy_support_precision`: fraction of greedy sequences on teacher support
    - `greedy_mode_a_fraction`: fraction of on-support greedy sequences in mode A
    """
    prompts = torch.randint(0, NUM_PROMPTS, (n,))
    sampled = rollout_policy(model, prompts, temperature=temperature)

    greedy_prompts = torch.arange(NUM_PROMPTS)
    greedy = rollout_policy(model, greedy_prompts, temperature=0.0)

    return {
        "sample_support_precision": support_precision(prompts, sampled),
        "sample_mode_a_fraction": mode_a_fraction(prompts, sampled),
        "greedy_support_precision": support_precision(greedy_prompts, greedy),
        "greedy_mode_a_fraction": mode_a_fraction(greedy_prompts, greedy),
    }


def train_multimodal(
    method: str = "forward_kl",
    use_prev_token: bool = False,
    steps: int = 150,
    batch_size: int = 128,
    lr: float = 3e-3,
    seed: int = 123,
) -> tuple[MultimodalPolicy, list[dict[str, float | str | int | bool]]]:
    """Train the multimodal toy under either forward or reverse KL.

    Args:
        method:
            `"forward_kl"` for teacher-sampled forward KL.
            `"reverse_kl"` for student-sampled reverse KL.
        use_prev_token:
            Whether to give the student access to the previous token.
            `False` is the intentionally misspecified and more interesting case.
        steps: Number of optimization steps.
        batch_size: Number of prompts per batch.
        lr: AdamW learning rate.
        seed: Random seed for reproducibility.

    Returns:
        `(model, logs)` where `logs` records evaluation metrics every 25 steps and
        at step 0.

    Exercise checks:
    - Compare logs for `"forward_kl"` and `"reverse_kl"` with
      `use_prev_token=False`.
    - Then set `use_prev_token=True` and observe that the pathology weakens.
    """
    torch.manual_seed(seed)
    model = MultimodalPolicy(use_prev_token=use_prev_token)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    logs: list[dict[str, float | str | int | bool]] = []

    for step in range(steps + 1):
        if step % 25 == 0:
            metrics = evaluate_model(model)
            logs.append(
                {
                    "method": method,
                    "use_prev_token": use_prev_token,
                    "step": step,
                    **metrics,
                }
            )
        if step == steps:
            break

        prompts = torch.randint(0, NUM_PROMPTS, (batch_size,))
        if method == "forward_kl":
            loss = forward_kl_loss(model, prompts)
        elif method == "reverse_kl":
            loss = reverse_kl_loss(model, prompts)
        else:
            raise ValueError(f"Unknown method: {method}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return model, logs
