from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from hard_negative_grip.listed_training import ListedContrastiveTrainer, ListedQADataset  # noqa: E402
from hard_negative_grip.losses import extract_prefix_divergence_groups  # noqa: E402


def test_first_divergence_examples_and_negative_token_deduplication() -> None:
    different_first_word = extract_prefix_divergence_groups(
        [10, 90, 91], [[11, 90, 91], [12, 90, 91]]
    )
    assert different_first_word == [
        {"t": 0, "positive_token_id": 10, "negative_token_ids": [11, 12]}
    ]

    shared_prefix_different_suffix = extract_prefix_divergence_groups(
        [30, 31, 32, 90, 91], [[30, 31, 33, 90, 91]]
    )
    assert shared_prefix_different_suffix == [
        {"t": 2, "positive_token_id": 32, "negative_token_ids": [33]}
    ]

    shared_wrong_first_token = extract_prefix_divergence_groups(
        [40, 41, 42], [[50, 60, 61], [50, 62, 63], [51, 41, 42]]
    )
    assert shared_wrong_first_token == [
        {"t": 0, "positive_token_id": 40, "negative_token_ids": [50, 51]}
    ]


class _BoundaryMergeTokenizer:
    """Toy tokenizer whose answer tag merges with the first relation token."""

    bos_token = None

    def __call__(self, text, truncation=True, padding=False, add_special_tokens=True):
        if text == "Q:":
            ids = [1, 2]
        elif text.startswith("Q:<answer>"):
            answer = text[len("Q:<answer>") :].split("</answer>", 1)[0]
            ids = [1, 2, 10 if answer == "Birthplace" else 11, 20, 21]
        elif text == "Q:<answer>":
            ids = [1, 2, 99]
        else:
            ids = [len(text), 7]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_dataset_tokenizes_each_branch_in_full_context() -> None:
    text = "Q:<answer>Birthplace</answer>EOS"
    dataset = ListedQADataset(
        [text],
        [
            {
                "positive_relation": "Birthplace",
                "listed_relations": ["Birthdate"],
                "prefix_text": "Q:<answer>",
            }
        ],
        _BoundaryMergeTokenizer(),
        include_branch_targets=True,
    )
    item = dataset[0]
    assert item["branch_prompt_len"] == 2
    assert item["branch_groups"] == [
        {"t": 0, "positive_token_id": 10, "negative_token_ids": [11]}
    ]


class _CountingLogitModel(torch.nn.Module):
    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.logits = torch.nn.Parameter(logits)
        self.forward_calls = 0

    def forward(self, input_ids, attention_mask, labels):
        self.forward_calls += 1
        return SimpleNamespace(loss=self.logits.sum() * 0.0, logits=self.logits)


def test_branch_gradients_use_shifted_gold_positions_and_one_forward() -> None:
    prompt_len = 2
    target_sequences = [
        [10, 20, 21, 22],
        [30, 31, 32, 33],
        [40, 41, 42, 43],
    ]
    negatives = [
        [[11, 20, 21, 22]],
        [[30, 31, 35, 33]],
        [[50, 51, 52, 53], [50, 54, 55, 56], [51, 41, 42, 43]],
    ]
    groups = [
        extract_prefix_divergence_groups(positive, negative)
        for positive, negative in zip(target_sequences, negatives)
    ]
    input_rows = [[1, 2, *target] for target in target_sequences]
    input_ids = torch.tensor(input_rows, dtype=torch.long)
    labels = input_ids.clone()
    logits = torch.zeros((3, input_ids.shape[1], 64), dtype=torch.float32)
    model = _CountingLogitModel(logits)

    trainer = ListedContrastiveTrainer.__new__(ListedContrastiveTrainer)
    trainer.lambda_candidate = 0.0
    trainer.lambda_branch = 0.5
    trainer.temperature = 1.0
    trainer.branch_temperature = 1.0
    trainer.candidate_loss_type = "infonce"
    trainer.preference_gamma = 0.5
    trainer.memory_size = 0
    trainer.relation_memory = []
    trainer.candidate_forwards = 0
    trainer.memory_forwards = 0
    trainer.last_generation_loss = 0.0
    trainer.last_candidate_loss = 0.0
    trainer.last_branch_loss = 0.0
    trainer.last_lambda_candidate = 0.0
    trainer._reset_loss_window()
    trainer.processing_class = None
    trainer.accelerator = None

    loss = trainer.compute_loss(
        model,
        {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
            "listed_relations": [[], [], []],
            "positive_relation": ["a", "b", "c"],
            "prefix_text": ["", "", ""],
            "prefix_ids": [[], [], []],
            "relation_ids": [[], [], []],
            "lambda_candidate": [None, None, None],
            "branch_prompt_len": [prompt_len, prompt_len, prompt_len],
            "branch_groups": groups,
        },
    )
    loss.backward()

    assert model.forward_calls == 1
    assert trainer.candidate_forwards == 0
    assert trainer.last_branch_loss > 0.0
    assert model.logits.grad is not None
    nonzero_rows = {
        (batch_index, position)
        for batch_index in range(model.logits.grad.shape[0])
        for position in range(model.logits.grad.shape[1])
        if bool((model.logits.grad[batch_index, position] != 0).any())
    }
    # First divergence t maps to absolute target position prompt_len+t and
    # causal predictor position prompt_len+t-1.
    assert nonzero_rows == {(0, 1), (1, 3), (2, 1)}

