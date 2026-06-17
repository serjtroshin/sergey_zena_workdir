from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def assert_close(actual, expected, atol: float = 1e-6, rtol: float = 1e-6) -> None:
    if not torch.is_tensor(actual):
        actual = torch.tensor(actual)
    if not torch.is_tensor(expected):
        expected = torch.tensor(expected, dtype=actual.dtype, device=actual.device)
    torch.testing.assert_close(actual, expected.to(actual.device), atol=atol, rtol=rtol)


def mask_before_first_eos(next_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """
    Args:
        next_ids: LongTensor [B, T] of generated token IDs.
        eos_id: EOS token ID.

    Returns:
        BoolTensor [B, T]. True iff token is strictly before the first EOS in that row.
        If a row has no EOS, every token in that row is True.
    """
    return torch.cummin((next_ids != eos_id).to(torch.bool), dim=-1)[0]


def gather_token_logprobs(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """
    Args:
        logits: FloatTensor [B, T, V].
        token_ids: LongTensor [B, T].

    Returns:
        FloatTensor [B, T] with log_softmax(logits)[b, t, token_ids[b, t]].
    """
    logp = F.log_softmax(logits, dim=-1)
    return torch.gather(logp, dim=-1, index=token_ids[..., None]).squeeze(-1)


def reverse_kl_estimate(
    logp_s: torch.Tensor,
    logp_t: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Args:
        logp_s: FloatTensor [B, T], student log-probs of sampled tokens.
        logp_t: FloatTensor [B, T], teacher log-probs of same sampled tokens.
        valid_mask: Bool or float Tensor [B, T].

    Returns:
        Scalar sampled reverse-KL estimate.
    """
    mask = valid_mask.to(logp_s.dtype)
    sum_kl = ((logp_s - logp_t) * mask).sum()
    count = mask.sum().clamp_min(1.0)
    return sum_kl / count


def opd_policy_gradient_loss(
    logp_s: torch.Tensor,
    logp_t: torch.Tensor,
    valid_mask: torch.Tensor,
    clip: float = 5.0,
) -> torch.Tensor:
    """
    Args:
        logp_s: FloatTensor [B, T], student log-probs. Should carry grad.
        logp_t: FloatTensor [B, T], teacher log-probs. Usually no grad.
        valid_mask: Bool or float Tensor [B, T].
        clip: symmetric clip for the advantage logp_t - logp_s.

    Returns:
        Scalar OPD policy-gradient surrogate loss.
    """
    mask = valid_mask.to(logp_s.dtype)
    clipped_adv = (logp_t - logp_s).clamp(-clip, clip).detach()
    count = mask.sum().clamp_min(1.0)
    return -(clipped_adv * logp_s * mask).sum() / count


def kl_div(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """
    Args:
        logp: FloatTensor [B, T, V].
        logq: FloatTensor [B, T, V].

    Returns:
        FloatTensor [B, T].
    """
    return (logp.exp() * (logp - logq)).sum(-1)


def masked_gjs_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    beta: float = 0.5,
    temperature: float = 1.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Args:
        student_logits: FloatTensor [B, T, V].
        teacher_logits: FloatTensor [B, T, V].
        labels: optional LongTensor [B, T]; labels == ignore_index are ignored.
        beta: float in [0, 1].
        temperature: positive float.
        ignore_index: ignored label value.

    Returns:
        Scalar average divergence over valid positions.
    """
    logp_student = F.log_softmax(student_logits / temperature, dim=-1)
    logp_teacher = F.log_softmax(teacher_logits / temperature, dim=-1)

    if beta == 0.0:
        divergence = kl_div(logp_teacher, logp_student)
    elif beta == 1.0:
        divergence = kl_div(logp_student, logp_teacher)
    else:
        weighted_probs = beta * logp_teacher.exp() + (1.0 - beta) * logp_student.exp()
        weighted_logp = weighted_probs.clamp_min(torch.finfo(weighted_probs.dtype).tiny).log()
        divergence = beta * kl_div(logp_teacher, weighted_logp)
        divergence = divergence + (1.0 - beta) * kl_div(logp_student, weighted_logp)

    if labels is None:
        return divergence.mean()

    mask = (labels != ignore_index).to(divergence.dtype)
    count = mask.sum().clamp_min(1.0)
    return (divergence * mask).sum() / count


def sequence_cross_entropy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Args:
        logits: FloatTensor [B, T, V].
        labels: LongTensor [B, T]; labels == ignore_index are ignored.

    Returns:
        Scalar masked cross-entropy.
    """
    logp = F.log_softmax(logits, dim=-1)
    mask = labels != ignore_index
    safe_labels = labels.masked_fill(~mask, 0)
    gathered_logp = torch.gather(logp, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    mask_f = mask.to(logp.dtype)
    return -(gathered_logp * mask_f).sum() / mask_f.sum().clamp_min(1.0)
