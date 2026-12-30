"""Diagnostics for JSON start-token learning and boundary failures."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


@torch.no_grad()
def first_token_metrics(model: Any, tasks: Sequence[dict[str, Any]], chars: Sequence[str], device: str | torch.device) -> dict[str, Any]:
    stoi = {char: index for index, char in enumerate(chars)}
    hits = 0
    ranks = []
    probabilities = []
    predictions = []
    for task in tasks:
        ids = torch.tensor([[stoi[char] for char in task["prompt"]]], device=device)
        logits, _ = model(ids)
        last = logits[0, -1].float()
        expected = stoi[task["completion"][0]]
        probabilities.append(float(last.softmax(dim=-1)[expected]))
        predicted = int(last.argmax())
        hits += int(predicted == expected)
        ranks.append(int((last > last[expected]).sum()) + 1)
        predictions.append(chars[predicted])
    if not tasks:
        raise ValueError("At least one task is required")
    return {
        "samples": len(tasks),
        "start_top1": hits,
        "mean_start_rank": sum(ranks) / len(ranks),
        "mean_expected_probability": sum(probabilities) / len(probabilities),
        "top1_characters": predictions,
    }
