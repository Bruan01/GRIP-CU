from __future__ import annotations

import torch


def _check_scores(positive: torch.Tensor, negatives: torch.Tensor) -> None:
    if positive.ndim != 1:
        raise ValueError("positive scores must have shape [batch]")
    if negatives.ndim != 2 or negatives.shape[0] != positive.shape[0]:
        raise ValueError("negative scores must have shape [batch, num_negatives]")
    if negatives.shape[1] < 1:
        raise ValueError("at least one negative score is required")


def candidate_infonce_loss(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """InfoNCE over a positive answer and its candidate negative answers."""
    _check_scores(positive_scores, negative_scores)
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = torch.cat([positive_scores.unsqueeze(1), negative_scores], dim=1) / temperature
    labels = torch.zeros(positive_scores.shape[0], dtype=torch.long, device=logits.device)
    return torch.nn.functional.cross_entropy(logits, labels)


def simpo_listwise_loss(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    temperature: float = 0.8864,
    gamma: float = 0.5,
) -> torch.Tensor:
    """Mean sequence-level SimPO-style preference loss over every negative."""
    _check_scores(positive_scores, negative_scores)
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = (positive_scores.unsqueeze(1) - negative_scores) / temperature - gamma
    return -torch.nn.functional.logsigmoid(logits).mean()


def hard_pairwise_simpo_loss(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    temperature: float = 0.8864,
    gamma: float = 0.5,
) -> torch.Tensor:
    """SimPO-style loss against only the highest-scoring, hardest negative."""
    _check_scores(positive_scores, negative_scores)
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    hardest = negative_scores.max(dim=-1).values
    logits = (positive_scores - hardest) / temperature - gamma
    return -torch.nn.functional.logsigmoid(logits).mean()
