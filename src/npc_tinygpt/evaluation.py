"""NPC generation, corrected language-model evaluation and paired bootstrap."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .contracts import (
    batch_duplicate_count,
    make_engine_preview,
    parse_generated,
    validate_against_task,
    validate_npc,
)
from .data import DATA_CLASS, region_labels
from .encoding import EncodedTask


@torch.no_grad()
def generate_json(model: Any, prompt: str, chars: Sequence[str], device: str | torch.device, max_new: int = 176) -> tuple[str, dict[str, Any] | None, list[str]]:
    stoi = {char: index for index, char in enumerate(chars)}
    missing = sorted(set(prompt) - set(stoi))
    if missing:
        raise ValueError(f"Prompt contains out-of-vocabulary characters: {missing}")
    ids = torch.tensor([[stoi[char] for char in prompt]], dtype=torch.long, device=device)
    completion = ""
    for _ in range(max_new):
        logits, _ = model(ids[:, -model.block:])
        next_id = int(logits[0, -1].argmax())
        ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
        completion += chars[next_id]
        if completion.rstrip().endswith("}"):
            value, errors = parse_generated(completion)
            if value is not None:
                return completion, value, errors
    value, errors = parse_generated(completion)
    return completion, value, errors


@torch.no_grad()
def evaluate_npc_loss(model: Any, encoded: Sequence[EncodedTask], device: str | torch.device, seq: int = 256, batch: int = 8) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(encoded), batch):
        chunk = encoded[start:start + batch]
        xs = torch.zeros((len(chunk), seq), dtype=torch.long)
        ys = torch.full((len(chunk), seq), -100, dtype=torch.long)
        for row, task in enumerate(chunk):
            xs[row, :len(task.inputs)] = torch.tensor(task.inputs)
            ys[row, :len(task.targets)] = torch.tensor(task.targets)
        _, loss = model(xs.to(device), ys.to(device))
        count = int((ys >= 0).sum())
        total_loss += float(loss) * count
        total_tokens += count
    if was_training:
        model.train()
    if not total_tokens:
        raise ValueError("No unmasked NPC targets")
    return total_loss / total_tokens


@torch.no_grad()
def evaluate_general_subset(model: Any, val_ids: torch.Tensor, seq: int, device: str | torch.device, blocks: int = 32) -> float:
    if len(val_ids) < blocks * seq + 1:
        raise ValueError("Validation corpus is too short for the requested monitor")
    was_training = model.training
    model.eval()
    xs = val_ids[:blocks * seq].view(blocks, seq).to(device)
    ys = val_ids[1:blocks * seq + 1].view(blocks, seq).to(device)
    _, loss = model(xs, ys)
    if was_training:
        model.train()
    return float(loss)


@torch.no_grad()
def evaluate_generation(model: Any, tasks: Sequence[dict[str, Any]], chars: Sequence[str], device: str | torch.device, limit: int) -> dict[str, int]:
    results = []
    for task in tasks[:limit]:
        _, npc, parse_errors = generate_json(model, task["prompt"], chars, device)
        task_errors = validate_against_task(npc, task) if npc is not None else ["no_valid_npc"]
        errors = sorted(set(parse_errors + task_errors))
        results.append({"json_valid": npc is not None, "task_valid": not errors})
    return {
        "samples": len(results),
        "json_valid": sum(row["json_valid"] for row in results),
        "task_valid": sum(row["task_valid"] for row in results),
    }


@torch.no_grad()
def evaluate_npc_dataset(
    model: Any,
    tasks: Sequence[dict[str, Any]],
    chars: Sequence[str],
    device: str | torch.device,
    max_new: int = 176,
    region_label: str | None = None,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    results = []
    for index, task in enumerate(tasks):
        completion, npc, parse_errors = generate_json(model, task["prompt"], chars, device, max_new)
        task_errors = validate_against_task(npc, task) if npc is not None else ["no_valid_npc"]
        errors = sorted(set(parse_errors + task_errors))
        item = {
            "index": index,
            "prompt": task["prompt"],
            "expected": task["npc"],
            "completion": completion,
            "npc": npc,
            "errors": errors,
            "schema_valid": npc is not None and not validate_npc(npc),
            "task_valid": not errors,
        }
        results.append(item)
    summary = {
        "data_class": tasks[0].get("data_class", DATA_CLASS) if tasks else DATA_CLASS,
        "test_regions": region_labels(tasks),
        "region_label": region_label or "derived_from_data",
        "test_samples": len(results),
        "json_valid": sum(item["npc"] is not None for item in results),
        "schema_valid": sum(item["schema_valid"] for item in results),
        "task_valid": sum(item["task_valid"] for item in results),
        "duplicate_names": batch_duplicate_count(results, "name"),
        "duplicate_ids": batch_duplicate_count(results, "id"),
        "production_ready": False,
    }
    if was_training:
        model.train()
    return {
        "summary": summary,
        "results": results,
        "engine_preview": make_engine_preview(results),
        "interpretation": "Technical demonstration only; not game canon, content-quality evidence or production readiness.",
    }


@torch.no_grad()
def evaluate_corrected(model: Any, val_ids: torch.Tensor, seq: int, device: str | torch.device, eval_batch: int = 32) -> dict[str, Any]:
    """Cover every predictable validation position with true next-token targets."""
    was_training = model.training
    model.eval()
    xs = val_ids[:-1]
    ys = val_ids[1:]
    n_full = len(xs) // seq
    block_nlls = []
    block_tokens = []
    for first in range(0, n_full, eval_batch):
        count = min(eval_batch, n_full - first)
        start = first * seq
        end = (first + count) * seq
        x = xs[start:end].view(count, seq).to(device)
        y = ys[start:end].view(count, seq).to(device)
        logits, _ = model(x)
        losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view(count, seq)
        block_nlls.extend(losses.float().mean(dim=1).cpu().tolist())
        block_tokens.extend([seq] * count)
    tail_start = n_full * seq
    if tail_start < len(xs):
        x = xs[tail_start:].view(1, -1).to(device)
        y = ys[tail_start:].view(1, -1).to(device)
        logits, _ = model(x)
        losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        block_nlls.append(float(losses.float().mean()))
        block_tokens.append(int(y.numel()))
    if was_training:
        model.train()
    if not block_tokens:
        raise ValueError("Validation corpus is empty")
    weights = np.asarray(block_tokens, dtype=np.float64)
    values = np.asarray(block_nlls, dtype=np.float64)
    nll = float(np.average(values, weights=weights))
    return {
        "ppl": float(math.exp(nll)),
        "nll": nll,
        "token_count": int(sum(block_tokens)),
        "block_count": len(block_tokens),
        "block_nlls": [float(value) for value in block_nlls],
        "block_tokens": block_tokens,
    }


def paired_bootstrap(baseline: dict[str, Any], candidate: dict[str, Any], n_boot: int = 1000, seed: int = 2030) -> dict[str, Any]:
    """Candidate minus baseline; negative values favor the candidate."""
    base = np.asarray(baseline["block_nlls"], dtype=np.float64)
    cand = np.asarray(candidate["block_nlls"], dtype=np.float64)
    weights = np.asarray(baseline["block_tokens"], dtype=np.float64)
    if not np.array_equal(weights, np.asarray(candidate["block_tokens"], dtype=np.float64)):
        raise ValueError("Validation blocks differ between models")
    if len(base) != len(cand) or not len(base):
        raise ValueError("Block NLL counts differ or are empty")
    diff = cand - base
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    sampled_weights = weights[indices]
    boots = (diff[indices] * sampled_weights).sum(axis=1) / sampled_weights.sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    mean_diff = float(np.average(diff, weights=weights))
    if hi < 0:
        interpretation = "candidate_significantly_better"
    elif lo > 0:
        interpretation = "candidate_significantly_worse"
    else:
        interpretation = "difference_not_significant"
    return {
        "definition": "candidate_minus_baseline_block_nll",
        "mean_diff": mean_diff,
        "ci95": [float(lo), float(hi)],
        "p_one_sided_no_improvement": float((boots >= 0).mean()),
        "interpretation": interpretation,
        "bootstrap_samples": n_boot,
        "seed": seed,
    }


def public_metrics(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key not in ("block_nlls", "block_tokens")}
