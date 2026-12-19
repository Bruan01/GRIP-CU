from __future__ import annotations

import math

import torch
import torch.nn.functional as F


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


def extract_prefix_divergence_groups(
    positive_ids: list[int] | tuple[int, ...],
    negative_sequences: list[list[int] | tuple[int, ...]],
) -> list[dict[str, int | list[int]]]:
    """Group unique competing token IDs by each negative's first divergence.

    Token IDs are full-context target slices: the answer text, closing answer
    marker, and sequence end token. A malformed identical or strict-prefix
    candidate is rejected because it has no unique first divergence.
    """
    positive = tuple(int(token) for token in positive_ids)
    if not positive:
        raise ValueError("positive target sequence must be non-empty")

    by_position: dict[int, set[int]] = {}
    seen_sequences: set[tuple[int, ...]] = set()
    for raw_negative in negative_sequences:
        negative = tuple(int(token) for token in raw_negative)
        if not negative:
            raise ValueError("negative target sequence must be non-empty")
        if negative == positive:
            raise ValueError("negative target sequence duplicates the positive")
        if negative in seen_sequences:
            continue
        seen_sequences.add(negative)

        divergence = next(
            (
                index
                for index, (positive_token, negative_token) in enumerate(
                    zip(positive, negative)
                )
                if positive_token != negative_token
            ),
            None,
        )
        if divergence is None:
            raise ValueError(
                "positive and negative targets are identical or one is a strict prefix"
            )
        by_position.setdefault(divergence, set()).add(negative[divergence])

    return [
        {
            "t": position,
            "positive_token_id": positive[position],
            "negative_token_ids": sorted(negative_tokens),
        }
        for position, negative_tokens in sorted(by_position.items())
    ]


def prefix_divergence_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    prompt_lengths: list[int] | tuple[int, ...],
    divergence_groups: list[list[dict]],
    temperature: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Compute PDA loss from the generation forward's causal-LM logits.

    ``t`` indexes the answer target sequence. Since a causal LM's ``logits[p]``
    predicts ``input_ids[p + 1]``, target position ``prompt_len + t`` is scored
    from logit position ``prompt_len + t - 1``. The CE is computed only over
    the gold token and unique first-divergence competitors at that position.
    Optional ``negative_weights`` in a group multiply each competitor's
    denominator mass; weights must already be normalized to mean one.

    Returns the mean over eligible samples and the number of eligible samples.
    No model invocation occurs here.
    """
    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, sequence, vocabulary]")
    if labels.ndim != 2 or labels.shape != logits.shape[:2]:
        raise ValueError("labels must have shape [batch, sequence]")
    batch_size, sequence_length, vocab_size = logits.shape
    if len(prompt_lengths) != batch_size or len(divergence_groups) != batch_size:
        raise ValueError("PDA metadata batch dimensions must match logits")
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be a finite positive number")

    sample_losses: list[torch.Tensor] = []
    supervised_labels: list[torch.Tensor] = []
    expected_positive_ids: list[int] = []
    for batch_index, groups in enumerate(divergence_groups):
        if not groups:
            continue
        prompt_length = int(prompt_lengths[batch_index])
        position_losses: list[torch.Tensor] = []
        seen_positions: set[int] = set()
        for group in groups:
            target_offset = int(group["t"])
            target_position = prompt_length + target_offset
            predictor_position = target_position - 1
            positive_id = int(group["positive_token_id"])
            negative_ids = [int(token) for token in group["negative_token_ids"]]
            if target_offset < 0 or predictor_position < 0 or target_position >= sequence_length:
                raise ValueError("PDA target position is outside the model sequence")
            if target_offset in seen_positions:
                raise ValueError("PDA groups must contain at most one group per t")
            seen_positions.add(target_offset)
            if not negative_ids or positive_id in negative_ids:
                raise ValueError("each PDA group needs unique non-gold competitors")
            if len(set(negative_ids)) != len(negative_ids):
                raise ValueError("PDA competitor token IDs must be deduplicated")
            if min([positive_id, *negative_ids]) < 0 or max([positive_id, *negative_ids]) >= vocab_size:
                raise ValueError("PDA token ID is outside the model vocabulary")
            supervised_labels.append(labels[batch_index, target_position])
            expected_positive_ids.append(positive_id)

            token_ids = torch.tensor(
                [positive_id, *negative_ids], dtype=torch.long, device=logits.device
            )
            branch_logits = logits[batch_index, predictor_position].index_select(
                0, token_ids
            ).float() / temperature
            raw_weights = group.get("negative_weights")
            if raw_weights is not None:
                weights = [float(weight) for weight in raw_weights]
                if len(weights) != len(negative_ids):
                    raise ValueError("negative_weights must align with competitor IDs")
                if any(weight <= 0 or not math.isfinite(weight) for weight in weights):
                    raise ValueError("negative weights must be finite and positive")
                log_weights = branch_logits.new_tensor(weights).log()
                branch_logits = torch.cat(
                    [branch_logits[:1], branch_logits[1:] + log_weights]
                )
            position_losses.append(
                torch.logsumexp(branch_logits, dim=0) - branch_logits[0]
            )
        sample_losses.append(torch.stack(position_losses).mean())

    if supervised_labels:
        observed = torch.stack(supervised_labels)
        expected = torch.tensor(
            expected_positive_ids, dtype=labels.dtype, device=labels.device
        )
        if not torch.equal(observed, expected):
            raise ValueError(
                "PDA gold tokens do not match active shifted generation labels"
            )
    if not sample_losses:
        return logits.new_zeros((), dtype=torch.float32), 0
    return torch.stack(sample_losses).mean(), len(sample_losses)
