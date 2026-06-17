import json
from pathlib import Path


def md(cells, text: str) -> None:
    cells.append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": text.strip("\n").splitlines(keepends=True),
        }
    )


def code(cells, text: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True),
        }
    )


def build_notebook() -> dict:
    cells: list[dict] = []

    md(
        cells,
        """
# Multimodal KL Exercise

This notebook is a real implementation exercise for understanding the difference between:

- forward KL: `KL(T || S)`
- reverse KL: `KL(S || T)`

The goal is to build a toy setup where a teacher has a two-mode distribution over full sequences, while the student is deliberately misspecified and cannot represent that multimodal structure exactly.

## What you should observe

If the student cannot track which mode it started following, then:

- forward KL tends to be mode-covering
- reverse KL tends to be mode-seeking
- reverse KL should usually produce fewer off-support hybrid sequences

## How to use the notebook

Each task has:

1. a function stub
2. a precise docstring
3. a checkpoint test cell immediately after it

Implement one function at a time, then run the next test cell.
""",
    )

    code(
        cells,
        """
import sys
from pathlib import Path

repo_root = Path.cwd()
src_path = repo_root / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))
else:
    raise RuntimeError(f"Could not find src/ under {repo_root}")

import torch
import torch.nn as nn
import torch.nn.functional as F

from opd_utils.losses import masked_gjs_loss

torch.set_printoptions(linewidth=120)
torch.manual_seed(0)

NUM_PROMPTS = 4
VOCAB_SIZE = 8
MAX_STEPS = 4
START_ID = VOCAB_SIZE
""",
    )

    md(
        cells,
        """
## Setup

We will use a tiny policy network as the student.

The interesting part is the `use_prev_token` flag:

- `use_prev_token=False`: the student is intentionally misspecified
- `use_prev_token=True`: the student is more expressive and can track branch identity much better

For the main exercise, keep `use_prev_token=False`.
""",
    )

    code(
        cells,
        """
class MultimodalPolicy(nn.Module):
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

        h = torch.cat(
            [
                self.prompt_emb(prompt_ids),
                self.prev_emb(prev_tokens),
                self.step_emb(step_ids),
            ],
            dim=-1,
        )
        return self.net(h)
""",
    )

    md(
        cells,
        """
## Task 1: Teacher Modes

For each prompt `p`, define two valid full sequences:

- mode A: `[p, p+1, p, p+1] mod VOCAB_SIZE`
- mode B: `[p+2, p+3, p+2, p+3] mod VOCAB_SIZE`

This makes the teacher multimodal at the sequence level.
""",
    )

    code(
        cells,
        """
def teacher_mode_sequences(prompt_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Return the teacher's two valid full sequences for each prompt.

    Args:
        prompt_ids: LongTensor [B] with values in [0, NUM_PROMPTS).

    Returns:
        (mode_a, mode_b), each a LongTensor [B, MAX_STEPS].

    Required behavior:
    - mode_a[b] = [p, p+1, p, p+1] mod VOCAB_SIZE
    - mode_b[b] = [p+2, p+3, p+2, p+3] mod VOCAB_SIZE
      where p = prompt_ids[b]

    Notes:
    - Use modular arithmetic so token IDs always stay in [0, VOCAB_SIZE).
    - The output must have exactly MAX_STEPS columns.
    \"\"\"
    raise NotImplementedError(\"Implement Task 1\")
""",
    )

    code(
        cells,
        """
prompts = torch.tensor([0, 1, 3])
mode_a, mode_b = teacher_mode_sequences(prompts)

torch.testing.assert_close(
    mode_a,
    torch.tensor([
        [0, 1, 0, 1],
        [1, 2, 1, 2],
        [3, 4, 3, 4],
    ]),
)

torch.testing.assert_close(
    mode_b,
    torch.tensor([
        [2, 3, 2, 3],
        [3, 4, 3, 4],
        [5, 6, 5, 6],
    ]),
)

print(\"Task 1 passed\")
""",
    )

    md(
        cells,
        """
## Task 2: Sampling Teacher Sequences

The teacher samples one of the two modes.

This is where the sequence-level multimodality enters the problem.
""",
    )

    code(
        cells,
        """
def sample_teacher_sequences(
    prompt_ids: torch.Tensor,
    p_mode_a: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Sample full teacher sequences from the two-mode mixture.

    Args:
        prompt_ids: LongTensor [B].
        p_mode_a: Probability of choosing mode A. Must lie in [0, 1].

    Returns:
        (tokens, mode_ids) where:
        - tokens is LongTensor [B, MAX_STEPS]
        - mode_ids is LongTensor [B] with 0 for mode A and 1 for mode B

    Required behavior:
    - If p_mode_a == 1.0, every sample must come from mode A.
    - If p_mode_a == 0.0, every sample must come from mode B.
    - For intermediate values, sample independently for each batch item.

    Implementation hint:
    - Build mode A and mode B first.
    - Sample a boolean mask of shape [B].
    - Use torch.where to choose the final sequence row-by-row.
    \"\"\"
    raise NotImplementedError(\"Implement Task 2\")
""",
    )

    code(
        cells,
        """
prompts = torch.arange(NUM_PROMPTS)
mode_a, mode_b = teacher_mode_sequences(prompts)

tokens_a, ids_a = sample_teacher_sequences(prompts, p_mode_a=1.0)
tokens_b, ids_b = sample_teacher_sequences(prompts, p_mode_a=0.0)

torch.testing.assert_close(tokens_a, mode_a)
torch.testing.assert_close(tokens_b, mode_b)
torch.testing.assert_close(ids_a, torch.zeros_like(prompts))
torch.testing.assert_close(ids_b, torch.ones_like(prompts))

print(\"Task 2 passed\")
""",
    )

    md(
        cells,
        """
## Task 3: Teacher Support Check

A generated sequence is on support if it matches mode A or mode B exactly.

This helper will later let us measure whether a student produces valid teacher-style sequences or invalid hybrids.
""",
    )

    code(
        cells,
        """
def support_matches(prompt_ids: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    \"\"\"Check whether each sequence matches teacher mode A or mode B exactly.

    Args:
        prompt_ids: LongTensor [B].
        tokens: LongTensor [B, MAX_STEPS].

    Returns:
        BoolTensor [B, 2] where:
        - out[b, 0] is True iff tokens[b] == mode_a[b]
        - out[b, 1] is True iff tokens[b] == mode_b[b]

    Required behavior:
    - Teacher samples should match exactly one mode.
    - Hybrid sequences should match neither mode.

    Implementation hint:
    - Compare `tokens` against mode A and mode B elementwise.
    - Reduce across the time dimension with `.all(dim=-1)`.
    - Stack the two boolean results along the last dimension.
    \"\"\"
    raise NotImplementedError(\"Implement Task 3\")
""",
    )

    code(
        cells,
        """
prompts = torch.tensor([0, 0, 1])
mode_a, mode_b = teacher_mode_sequences(prompts)
hybrid = torch.stack([
    mode_a[0],
    mode_b[1],
    torch.tensor([1, 4, 1, 4]),
], dim=0)

matches = support_matches(prompts, hybrid)
expected = torch.tensor([
    [True, False],
    [False, True],
    [False, False],
])

torch.testing.assert_close(matches, expected)
print(\"Task 3 passed\")
""",
    )

    md(
        cells,
        """
## Task 4: Build Autoregressive Contexts

Losses are applied at each next-token prediction step.

Given a full sequence `y = [y_0, ..., y_{T-1}]`, construct:

- `prompts[b, t] = prompt_ids[b]`
- `prev_tokens[b, 0] = START_ID`
- `prev_tokens[b, t] = y_{t-1}` for `t > 0`
- `step_ids[b, t] = t`
""",
    )

    code(
        cells,
        """
def build_rollout_contexts(prompt_ids: torch.Tensor, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    \"\"\"Convert full sequences into autoregressive training contexts.

    Args:
        prompt_ids: LongTensor [B].
        tokens: LongTensor [B, MAX_STEPS].

    Returns:
        (prompts, prev_tokens, step_ids), each of shape [B, MAX_STEPS].

    Required behavior:
    - prompts repeats each prompt ID across time
    - prev_tokens begins with START_ID and then shifts the sequence right by one
    - step_ids contains 0, 1, ..., MAX_STEPS-1 in every row

    Implementation hint:
    - Use torch.cat to prepend START_ID.
    - Use torch.arange for the step IDs.
    - Use broadcasting / expand to copy prompt IDs across time.
    \"\"\"
    raise NotImplementedError(\"Implement Task 4\")
""",
    )

    code(
        cells,
        """
prompts = torch.tensor([2, 3])
tokens = torch.tensor([
    [2, 3, 2, 3],
    [5, 6, 5, 6],
])

prompts_ctx, prev_ctx, steps_ctx = build_rollout_contexts(prompts, tokens)

torch.testing.assert_close(prompts_ctx, torch.tensor([[2, 2, 2, 2], [3, 3, 3, 3]]))
torch.testing.assert_close(prev_ctx[:, 0], torch.tensor([START_ID, START_ID]))
torch.testing.assert_close(prev_ctx[:, 1:], tokens[:, :-1])
torch.testing.assert_close(steps_ctx, torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]))

print(\"Task 4 passed\")
""",
    )

    md(
        cells,
        """
## Task 5: Teacher Prefix-Conditioned Logits

This is the most important helper in the notebook.

The teacher is a mixture over full sequences, but distillation needs a next-token distribution at each step.

At step `t`, you should look at the prefix `tokens[:, :t]` and ask:

- Is mode A still consistent with that prefix?
- Is mode B still consistent with that prefix?

Then define the next-token distribution as follows:

- if both modes are still consistent: 50/50 mixture over their next tokens
- if only one mode is still consistent: deterministic on that mode's next token
- if neither mode is consistent: uniform over the vocabulary

Finally, apply a small probability floor `smoothing`, then return log-probabilities.
""",
    )

    code(
        cells,
        """
def teacher_logits_for_sequences(
    prompt_ids: torch.Tensor,
    tokens: torch.Tensor,
    smoothing: float = 1e-4,
) -> torch.Tensor:
    \"\"\"Compute teacher next-token log-probabilities along the prefixes of `tokens`.

    Args:
        prompt_ids: LongTensor [B].
        tokens: LongTensor [B, MAX_STEPS].
        smoothing: Small non-negative probability floor applied to every token.
            Must satisfy 0 <= smoothing < 1 / VOCAB_SIZE.

    Returns:
        FloatTensor [B, MAX_STEPS, VOCAB_SIZE] of log-probabilities.

    Required behavior:
    - At t=0, both modes are active, so probability mass is split equally between
      the first token of mode A and the first token of mode B.
    - After a prefix that matches only mode A, the next-token distribution should
      collapse onto mode A's next token.
    - After a prefix that matches neither mode, the distribution should be uniform
      before smoothing.
    - The returned tensor must contain log-probabilities, not raw probabilities.

    Implementation outline:
    1. Build mode A and mode B.
    2. Track which modes are still active for each batch item.
    3. For each timestep, construct a probability vector over the vocabulary.
    4. Apply smoothing.
    5. Take log.

    Practical hint:
    - A simple Python loop over timesteps is completely fine here.
    \"\"\"
    raise NotImplementedError(\"Implement Task 5\")
""",
    )

    code(
        cells,
        """
prompts = torch.tensor([0, 0, 0])
tokens = torch.tensor([
    [0, 1, 0, 1],
    [2, 3, 2, 3],
    [0, 3, 0, 3],
])

logp = teacher_logits_for_sequences(prompts, tokens, smoothing=0.0)
probs = logp.exp()

assert abs(probs[0, 0, 0].item() - 0.5) < 1e-6
assert abs(probs[0, 0, 2].item() - 0.5) < 1e-6
assert abs(probs[0, 1, 1].item() - 1.0) < 1e-6
assert abs(probs[1, 1, 3].item() - 1.0) < 1e-6
assert abs(probs[2, 2].sum().item() - 1.0) < 1e-6
assert torch.allclose(probs[2, 2], torch.full((VOCAB_SIZE,), 1.0 / VOCAB_SIZE))

print(\"Task 5 passed\")
""",
    )

    md(cells, "## Provided Helper: Student Rollout\n\nYou do not need to implement the sampling loop.")

    code(
        cells,
        """
@torch.no_grad()
def rollout_policy(
    model: MultimodalPolicy,
    prompt_ids: torch.Tensor,
    temperature: float = 1.0,
    max_steps: int = MAX_STEPS,
) -> torch.Tensor:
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
""",
    )

    md(cells, "## Task 6: Forward KL Loss\n\nForward KL uses teacher-sampled sequences and compares `KL(T || S)` on the contexts induced by those sequences.\n\nThis is the mode-covering objective.")

    code(
        cells,
        """
def forward_kl_loss(
    model: MultimodalPolicy,
    prompt_ids: torch.Tensor,
    p_mode_a: float = 0.5,
) -> torch.Tensor:
    \"\"\"Compute forward-KL distillation loss on teacher-sampled sequences.

    Args:
        model: Student policy.
        prompt_ids: LongTensor [B].
        p_mode_a: Teacher probability of choosing mode A.

    Returns:
        Scalar tensor.

    Required procedure:
    1. Sample teacher sequences.
    2. Build the autoregressive contexts induced by those teacher sequences.
    3. Compute student logits on those contexts.
    4. Compute teacher log-probabilities on those same contexts.
    5. Return KL(T || S) using `masked_gjs_loss(..., beta=0.0)`.

    Notes:
    - The numeric label values do not matter here; you only need a mask.
    - A zero tensor with the same shape as `tokens` is fine for labels.
    \"\"\"
    raise NotImplementedError(\"Implement Task 6\")
""",
    )

    code(
        cells,
        """
torch.manual_seed(0)
model = MultimodalPolicy(use_prev_token=False)
prompts = torch.arange(NUM_PROMPTS)
loss = forward_kl_loss(model, prompts)
assert loss.ndim == 0
assert torch.isfinite(loss)
print(\"Task 6 passed\")
""",
    )

    md(cells, "## Task 7: Reverse KL Loss\n\nReverse KL uses student-sampled sequences and compares `KL(S || T)` on the contexts induced by those sequences.\n\nThis is the mode-seeking objective.")

    code(
        cells,
        """
def reverse_kl_loss(
    model: MultimodalPolicy,
    prompt_ids: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    \"\"\"Compute reverse-KL distillation loss on student-sampled sequences.

    Args:
        model: Student policy.
        prompt_ids: LongTensor [B].
        temperature: Sampling temperature for student rollouts.

    Returns:
        Scalar tensor.

    Required procedure:
    1. Sample sequences from the student.
    2. Build the autoregressive contexts induced by those student sequences.
    3. Compute student logits on those contexts.
    4. Compute teacher log-probabilities on those same contexts.
    5. Return KL(S || T) using `masked_gjs_loss(..., beta=1.0)`.

    Important detail:
    - The teacher distribution must be evaluated on the prefixes of the student
      sequences, even when those prefixes are off teacher support.
    \"\"\"
    raise NotImplementedError(\"Implement Task 7\")
""",
    )

    code(
        cells,
        """
torch.manual_seed(0)
model = MultimodalPolicy(use_prev_token=False)
prompts = torch.arange(NUM_PROMPTS)
loss = reverse_kl_loss(model, prompts)
assert loss.ndim == 0
assert torch.isfinite(loss)
print(\"Task 7 passed\")
""",
    )

    md(
        cells,
        """
## Task 8: Evaluation Metrics

We want two simple diagnostics:

- support precision: what fraction of generated sequences are valid teacher sequences?
- mode A fraction: among the on-support sequences, how often do we get mode A?

Interpretation:

- low support precision -> many hybrid sequences
- mode A fraction near 0 or 1 -> collapse to one branch
- mode A fraction near 0.5 -> both branches are being covered
""",
    )

    code(
        cells,
        """
def support_precision(prompt_ids: torch.Tensor, tokens: torch.Tensor) -> float:
    \"\"\"Return the fraction of sequences that lie exactly on teacher support.

    Args:
        prompt_ids: LongTensor [B].
        tokens: LongTensor [B, MAX_STEPS].

    Returns:
        Python float in [0, 1].

    Required behavior:
    - A sequence counts as on-support if it matches mode A or mode B exactly.
    - Return the mean fraction across the batch.
    \"\"\"
    raise NotImplementedError(\"Implement Task 8a\")


def mode_a_fraction(prompt_ids: torch.Tensor, tokens: torch.Tensor) -> float:
    \"\"\"Return the fraction of on-support sequences that choose mode A.

    Args:
        prompt_ids: LongTensor [B].
        tokens: LongTensor [B, MAX_STEPS].

    Returns:
        Python float in [0, 1].

    Required behavior:
    - Restrict attention to sequences that are on support.
    - Among those sequences, return the fraction that match mode A.
    - If no sequence is on support, return 0.5 as a neutral sentinel value.
    \"\"\"
    raise NotImplementedError(\"Implement Task 8b\")
""",
    )

    code(
        cells,
        """
prompts = torch.tensor([0, 0, 1, 1])
tokens = torch.tensor([
    [0, 1, 0, 1],
    [2, 3, 2, 3],
    [1, 2, 1, 2],
    [1, 4, 1, 4],
])

assert abs(support_precision(prompts, tokens) - 0.75) < 1e-6
assert abs(mode_a_fraction(prompts, tokens) - (2.0 / 3.0)) < 1e-6
print(\"Task 8 passed\")
""",
    )

    md(cells, "## Provided Helper: Evaluation Bundle")

    code(
        cells,
        """
@torch.no_grad()
def evaluate_model(
    model: MultimodalPolicy,
    n: int = 256,
    temperature: float = 1.0,
) -> dict[str, float]:
    prompts = torch.randint(0, NUM_PROMPTS, (n,))
    sampled = rollout_policy(model, prompts, temperature=temperature)

    greedy_prompts = torch.arange(NUM_PROMPTS)
    greedy = rollout_policy(model, greedy_prompts, temperature=0.0)

    return {
        \"sample_support_precision\": support_precision(prompts, sampled),
        \"sample_mode_a_fraction\": mode_a_fraction(prompts, sampled),
        \"greedy_support_precision\": support_precision(greedy_prompts, greedy),
        \"greedy_mode_a_fraction\": mode_a_fraction(greedy_prompts, greedy),
    }
""",
    )

    md(cells, "## Provided Helper: Training Loop\n\nYou do not need to implement the optimizer loop. The point of the exercise is the distributions and losses.")

    code(
        cells,
        """
def train_multimodal(
    method: str = \"forward_kl\",
    use_prev_token: bool = False,
    steps: int = 150,
    batch_size: int = 128,
    lr: float = 3e-3,
    seed: int = 123,
) -> tuple[MultimodalPolicy, list[dict[str, float | str | int | bool]]]:
    torch.manual_seed(seed)
    model = MultimodalPolicy(use_prev_token=use_prev_token)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    logs = []

    for step in range(steps + 1):
        if step % 25 == 0:
            metrics = evaluate_model(model)
            logs.append(
                {
                    \"method\": method,
                    \"use_prev_token\": use_prev_token,
                    \"step\": step,
                    **metrics,
                }
            )
        if step == steps:
            break

        prompts = torch.randint(0, NUM_PROMPTS, (batch_size,))
        if method == \"forward_kl\":
            loss = forward_kl_loss(model, prompts)
        elif method == \"reverse_kl\":
            loss = reverse_kl_loss(model, prompts)
        else:
            raise ValueError(f\"Unknown method: {method}\")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return model, logs
""",
    )

    md(cells, "## Final Checkpoint\n\nThis cell checks the full notebook implementation before you run experiments.")

    code(
        cells,
        """
def run_all_checks():
    prompts = torch.arange(NUM_PROMPTS)

    mode_a, mode_b = teacher_mode_sequences(prompts)
    assert mode_a.shape == (NUM_PROMPTS, MAX_STEPS)
    assert mode_b.shape == (NUM_PROMPTS, MAX_STEPS)

    sampled, mode_ids = sample_teacher_sequences(prompts, p_mode_a=0.5)
    assert sampled.shape == (NUM_PROMPTS, MAX_STEPS)
    assert mode_ids.shape == (NUM_PROMPTS,)

    matches = support_matches(prompts, sampled)
    assert matches.shape == (NUM_PROMPTS, 2)
    assert matches.any(dim=-1).all()

    prompts_ctx, prev_ctx, step_ctx = build_rollout_contexts(prompts, sampled)
    assert prompts_ctx.shape == prev_ctx.shape == step_ctx.shape == (NUM_PROMPTS, MAX_STEPS)

    teacher_logp = teacher_logits_for_sequences(prompts, sampled)
    assert teacher_logp.shape == (NUM_PROMPTS, MAX_STEPS, VOCAB_SIZE)
    assert torch.isfinite(teacher_logp).all()

    model = MultimodalPolicy(use_prev_token=False)
    student_tokens = rollout_policy(model, prompts)
    assert student_tokens.shape == (NUM_PROMPTS, MAX_STEPS)

    fwd = forward_kl_loss(model, prompts)
    rev = reverse_kl_loss(model, prompts)
    assert torch.isfinite(fwd)
    assert torch.isfinite(rev)

    metrics = evaluate_model(model, n=32)
    assert set(metrics) == {
        \"sample_support_precision\",
        \"sample_mode_a_fraction\",
        \"greedy_support_precision\",
        \"greedy_mode_a_fraction\",
    }

    print(\"All notebook checks passed\")

run_all_checks()
""",
    )

    md(
        cells,
        """
## Experiment: Forward KL vs Reverse KL

Once every task passes, run the next cell and compare the final metrics.

Questions to answer:

1. Which method produces higher support precision?
2. Which method covers both modes more evenly?
3. What changes if you set `use_prev_token=True`?
""",
    )

    code(
        cells,
        """
for method in [\"forward_kl\", \"reverse_kl\"]:
    model, logs = train_multimodal(method=method, use_prev_token=False, steps=150, batch_size=128, seed=123)
    print(method)
    print(logs[-1])
    print()
""",
    )

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    notebook = build_notebook()
    out = Path("/Users/istar/a_folder/simple_opd/multimodal_kl_exercise.ipynb")
    out.write_text(json.dumps(notebook, indent=2))
    print(out)


if __name__ == "__main__":
    main()
