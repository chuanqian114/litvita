"""Token-weighted causal loss with explicit prompt and padding masks."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def weighted_token_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    if logits.shape[:2] != targets.shape or targets.shape != weights.shape:
        raise ValueError("logits, targets and weights have incompatible shapes")
    if (weights < 0).any():
        raise ValueError("weights must be non-negative")
    losses = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(targets.shape)
    effective_weights = weights * (targets != -100)
    denominator = effective_weights.sum()
    if float(denominator) <= 0:
        raise ValueError("at least one unmasked target is required")
    return (losses * effective_weights).sum() / denominator


def npc_loss_weights(
    targets: torch.Tensor,
    prompt_lengths: list[int],
    start_weight: float = 8.0,
    end_weight: float = 4.0,
) -> torch.Tensor:
    """Weight the first and last target of each aligned, un-padded completion."""
    if targets.ndim != 2 or len(prompt_lengths) != targets.shape[0]:
        raise ValueError("invalid targets or prompt lengths")
    if start_weight <= 0 or end_weight <= 0:
        raise ValueError("boundary weights must be positive")
    weights = torch.ones_like(targets, dtype=torch.float32)
    for row, prompt_length in enumerate(prompt_lengths):
        answer_positions = int((targets[row] != -100).sum())
        if prompt_length < 1 or answer_positions < 1:
            raise ValueError("invalid prompt or empty answer")
        first = prompt_length - 1
        last = first + answer_positions - 1
        if first >= targets.shape[1] or last >= targets.shape[1]:
            raise ValueError("answer boundary is outside the sequence")
        if int((targets[row, :first] != -100).sum()) or int((targets[row, last + 1:] != -100).sum()):
            raise ValueError("unmasked targets must form one completion span")
        weights[row, first] = start_weight
        weights[row, last] = end_weight
    return weights
