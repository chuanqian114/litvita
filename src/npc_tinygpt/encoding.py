"""Aligned character encoding and completion-only NPC batch construction."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .objective import npc_loss_weights


@dataclass(frozen=True)
class EncodedTask:
    inputs: tuple[int, ...]
    targets: tuple[int, ...]
    prompt_length: int


def encode_tasks(tasks: Sequence[dict[str, Any]], chars: Sequence[str], seq: int = 256) -> list[EncodedTask]:
    stoi = {char: index for index, char in enumerate(chars)}
    if len(stoi) != len(chars):
        raise ValueError("chars must be unique")
    encoded = []
    for index, task in enumerate(tasks):
        prompt = task["prompt"]
        completion = task["completion"]
        full_text = task.get("full_text", prompt + completion)
        if full_text != prompt + completion:
            raise ValueError(f"task {index}: full_text must equal prompt + completion")
        if not prompt or not completion:
            raise ValueError(f"task {index}: prompt and completion must be non-empty")
        missing = sorted(set(full_text) - set(stoi))
        if missing:
            raise ValueError(f"task {index}: out-of-vocabulary characters: {missing}")
        full_ids = [stoi[char] for char in full_text]
        if len(full_ids) > seq:
            raise ValueError(f"task {index}: {len(full_ids)} characters exceed seq={seq}")
        prompt_length = len(prompt)
        targets = full_ids[1:]
        targets[:prompt_length - 1] = [-100] * (prompt_length - 1)
        encoded.append(EncodedTask(tuple(full_ids[:-1]), tuple(targets), prompt_length))
    return encoded


def npc_batch(
    encoded: Sequence[EncodedTask],
    batch: int,
    seq: int,
    device: str | torch.device,
    rng: random.Random,
    start_weight: float = 8.0,
    end_weight: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not encoded or batch < 1:
        raise ValueError("encoded tasks and a positive batch size are required")
    xs = torch.zeros((batch, seq), dtype=torch.long)
    ys = torch.full((batch, seq), -100, dtype=torch.long)
    prompt_lengths = []
    for row in range(batch):
        task = rng.choice(encoded)
        if len(task.inputs) > seq:
            raise ValueError("encoded task exceeds the requested sequence length")
        xs[row, :len(task.inputs)] = torch.tensor(task.inputs)
        ys[row, :len(task.targets)] = torch.tensor(task.targets)
        prompt_lengths.append(task.prompt_length)
    xs = xs.to(device)
    ys = ys.to(device)
    weights = npc_loss_weights(ys, prompt_lengths, start_weight, end_weight)
    return xs, ys, weights
