from __future__ import annotations

"""Small, testable OPD/GKD exercise.

Suggested learning path:
1. Read `teacher_target_tokens` to understand the fixed teacher rule.
2. Run `rollout_teacher` and `build_contexts` on a few prompts and inspect the tensors.
3. Compare `gkd_loss_on_sequences` with `pg_loss_on_student_rollouts`.
4. Use `train_toy` to see how the student improves under each method.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import gather_token_logprobs, masked_gjs_loss, opd_policy_gradient_loss

NUM_PROMPTS = 5
VOCAB_SIZE = 5
MAX_STEPS = 4
START_ID = VOCAB_SIZE


class TinyPolicy(nn.Module):
    """A tiny autoregressive student over a 5-token vocabulary."""

    def __init__(self, d_model: int = 32, hidden: int = 64):
        super().__init__()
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
        hidden = torch.cat(
            [
                self.prompt_emb(prompt_ids),
                self.prev_emb(prev_tokens),
                self.step_emb(step_ids),
            ],
            dim=-1,
        )
        return self.net(hidden)


def teacher_target_tokens(
    prompt_ids: torch.Tensor,
    prev_tokens: torch.Tensor,
    step_ids: torch.Tensor,
) -> torch.Tensor:
    """Return the teacher's preferred token at each position.

    Exercise:
    - For `step_ids == 0`, verify the target depends only on the prompt.
    - For later steps, verify the target advances from the previous token.
    """
    return torch.where(
        step_ids.eq(0),
        prompt_ids % VOCAB_SIZE,
        (prev_tokens + 1) % VOCAB_SIZE,
    )


def toy_teacher_logits(
    prompt_ids: torch.Tensor,
    prev_tokens: torch.Tensor,
    step_ids: torch.Tensor,
    strength: float = 5.0,
) -> torch.Tensor:
    """
    Fixed teacher policy.

    target = prompt_id                         when t == 0
    target = (previous_generated_token + 1) % V when t > 0
    """
    target = teacher_target_tokens(prompt_ids, prev_tokens, step_ids)
    logits = torch.full((*target.shape, VOCAB_SIZE), -strength, device=target.device)
    logits.scatter_(dim=-1, index=target.unsqueeze(-1), value=strength)
    return logits


@torch.no_grad()
def rollout_policy(
    model: TinyPolicy,
    prompt_ids: torch.Tensor,
    temperature: float = 0.8,
    max_steps: int = MAX_STEPS,
) -> torch.Tensor:
    """Sample or greedily decode from the student. Returns token IDs [B, T]."""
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


@torch.no_grad()
def rollout_teacher(prompt_ids: torch.Tensor, max_steps: int = MAX_STEPS) -> torch.Tensor:
    """Greedy rollout from the fixed teacher. Returns token IDs [B, T].

    Exercise:
    - Predict the full sequence for prompts `0..4` before running this.
    """
    batch_size = prompt_ids.shape[0]
    prev = torch.full((batch_size,), START_ID, dtype=torch.long, device=prompt_ids.device)
    tokens = []

    for step in range(max_steps):
        step_ids = torch.full((batch_size,), step, dtype=torch.long, device=prompt_ids.device)
        token = toy_teacher_logits(prompt_ids, prev, step_ids).argmax(dim=-1)
        tokens.append(token)
        prev = token

    return torch.stack(tokens, dim=1)


def build_contexts(prompt_ids: torch.Tensor, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert sampled tokens into autoregressive contexts `(prompt, prev_token, step)`.

    Exercise:
    - Confirm that the first `prev_token` is always `START_ID`.
    - Confirm that later `prev_token` values are the shifted sequence tokens.
    """
    batch_size, steps = tokens.shape
    prev = torch.cat(
        [
            torch.full((batch_size, 1), START_ID, dtype=torch.long, device=tokens.device),
            tokens[:, :-1],
        ],
        dim=1,
    )
    prompts = prompt_ids[:, None].expand(batch_size, steps)
    step_ids = torch.arange(steps, dtype=torch.long, device=tokens.device)[None, :].expand(batch_size, steps)
    return prompts, prev, step_ids


def gkd_loss_on_sequences(
    model: TinyPolicy,
    prompt_ids: torch.Tensor,
    tokens: torch.Tensor,
    beta: float = 0.0,
) -> torch.Tensor:
    """
    Full-distribution GKD loss on contexts induced by `tokens`.

    beta=0.0 gives KL(p_T || p_S), which is the most SFT-like choice.
    labels are only a mask here; their numeric values are ignored.

    Exercise:
    - Compare the loss on teacher rollouts versus student rollouts.
    """
    prompts, prev, step_ids = build_contexts(prompt_ids, tokens)
    student_logits = model(prompts, prev, step_ids)
    with torch.no_grad():
        teacher_logits = toy_teacher_logits(prompts, prev, step_ids)
    labels_as_mask = torch.zeros_like(tokens)
    return masked_gjs_loss(student_logits, teacher_logits, labels_as_mask, beta=beta)


def pg_loss_on_student_rollouts(
    model: TinyPolicy,
    prompt_ids: torch.Tensor,
    temperature: float = 0.8,
) -> torch.Tensor:
    """
    Sampled-token OPD policy-gradient loss.

    Rollouts are sampled with no grad. Then student log-probs are recomputed
    with grad, teacher log-probs are computed with no grad, and the surrogate
    loss is applied to the sampled tokens.

    Exercise:
    - Trace which tensors carry gradients and which ones are detached.
    """
    with torch.no_grad():
        tokens = rollout_policy(model, prompt_ids, temperature=temperature)

    prompts, prev, step_ids = build_contexts(prompt_ids, tokens)
    student_logits = model(prompts, prev, step_ids)
    with torch.no_grad():
        teacher_logits = toy_teacher_logits(prompts, prev, step_ids)

    logp_s = gather_token_logprobs(student_logits, tokens)
    logp_t = gather_token_logprobs(teacher_logits, tokens)
    valid_mask = torch.ones_like(tokens, dtype=torch.bool)
    return opd_policy_gradient_loss(logp_s, logp_t, valid_mask, clip=5.0)


@torch.no_grad()
def exact_match(model: TinyPolicy) -> float:
    prompts = torch.arange(NUM_PROMPTS)
    pred = rollout_policy(model, prompts, temperature=0.0)
    target = rollout_teacher(prompts)
    return (pred == target).all(dim=1).float().mean().item()


@torch.no_grad()
def rollout_kl(model: TinyPolicy, n: int = 512, temperature: float = 0.8) -> float:
    prompts = torch.randint(0, NUM_PROMPTS, (n,))
    tokens = rollout_policy(model, prompts, temperature=temperature)
    return gkd_loss_on_sequences(model, prompts, tokens, beta=0.0).item()


@torch.no_grad()
def all_greedy_sequences(model: TinyPolicy) -> tuple[torch.Tensor, torch.Tensor]:
    prompts = torch.arange(NUM_PROMPTS)
    return rollout_policy(model, prompts, temperature=0.0), rollout_teacher(prompts)


def train_toy(
    method: str = "gkd",
    lmbda: float = 1.0,
    beta: float = 0.0,
    steps: int = 200,
    batch_size: int = 128,
    lr: float = 3e-3,
    seed: int = 123,
) -> tuple[TinyPolicy, list[dict[str, float | str]]]:
    """Train the toy student and record periodic evaluation metrics.

    Exercise:
    - Run this with `method="gkd"` and `method="opd_pg"`.
    - Compare `exact_match` and `rollout_kl` across the two settings.
    """
    torch.manual_seed(seed)
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    logs: list[dict[str, float | str]] = []

    for step in range(steps + 1):
        if step % 25 == 0:
            logs.append(
                {
                    "method": method,
                    "lambda": lmbda,
                    "step": step,
                    "exact_match": exact_match(model),
                    "rollout_kl": rollout_kl(model),
                }
            )
        if step == steps:
            break

        prompts = torch.randint(0, NUM_PROMPTS, (batch_size,))

        if method == "gkd":
            with torch.no_grad():
                on_policy_tokens = rollout_policy(model, prompts, temperature=0.8)
                teacher_tokens = rollout_teacher(prompts)

            loss_on_policy = gkd_loss_on_sequences(model, prompts, on_policy_tokens, beta=beta)
            loss_teacher = gkd_loss_on_sequences(model, prompts, teacher_tokens, beta=beta)
            loss = lmbda * loss_on_policy + (1.0 - lmbda) * loss_teacher
        elif method == "opd_pg":
            loss = pg_loss_on_student_rollouts(model, prompts, temperature=0.8)
        else:
            raise ValueError(f"Unknown method: {method}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return model, logs
