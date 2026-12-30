"""Controlled NPC continuation training with validation-based model selection."""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .corpus import load_corpus, load_legacy_corpus, make_ids
from .data import read_jsonl
from .diagnostics import first_token_metrics
from .encoding import encode_tasks, npc_batch
from .evaluation import evaluate_general_subset, evaluate_generation, evaluate_npc_loss
from .model import TinyGPT
from .objective import weighted_token_loss


@dataclass
class TrainConfig:
    base: str
    train_data: str
    val_data: str
    output_dir: str = "runs"
    cache_dir: str = "data/corpus"
    corpus_mode: str = "unified"
    run_tag: str = "npc_boundary"
    steps: int = 600
    seed: int = 3112
    batch: int = 8
    seq: int = 256
    lr: float = 2e-6
    min_lr: float = 2e-7
    warmup: int = 20
    npc_ratio: float = 0.75
    start_weight: float = 8.0
    end_weight: float = 4.0
    eval_every: int = 200
    generation_limit: int = 4
    device: str = "cuda"
    require_cuda: bool = True
    smoke: bool = False

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> TrainConfig:
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"Unknown training config fields: {unknown}")
        return cls(**values)

    def validate(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]+", self.run_tag):
            raise ValueError("run_tag must contain lowercase letters, digits and underscores")
        if self.steps < 1 or self.batch < 1 or self.seq < 2 or self.eval_every < 1 or self.generation_limit < 1:
            raise ValueError("steps, batch, seq, eval_every and generation_limit must be positive")
        if not 0.0 < self.npc_ratio < 1.0:
            raise ValueError("npc_ratio must be between zero and one")
        if self.lr <= 0 or self.min_lr <= 0 or self.lr < self.min_lr:
            raise ValueError("learning rates must be positive and lr >= min_lr")
        if self.warmup < 0 or self.start_weight <= 0 or self.end_weight <= 0:
            raise ValueError("warmup must be non-negative and boundary weights positive")
        if self.corpus_mode not in {"unified", "legacy"}:
            raise ValueError("corpus_mode must be unified or legacy")


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def learning_rate_at(step: int, steps: int, base_lr: float, min_lr: float, warmup: int) -> float:
    if warmup and step <= warmup:
        return base_lr * step / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def load_model_from_checkpoint(path: str | Path, seq: int, device: str | torch.device) -> tuple[TinyGPT, dict[str, Any]]:
    """Load only tensor/primitive checkpoint data; never unpickle arbitrary objects."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    chars = blob["chars"]
    model = TinyGPT(
        len(chars),
        d_model=blob.get("dmodel", 768),
        n_layer=blob.get("nlayer", 12),
        n_head=blob.get("nhead", 16),
        n_kv=blob.get("nkv", 8),
        block=seq,
    ).to(device)
    model.load_state_dict(blob["model"], strict=True)
    return model, blob


def save_checkpoint(model: TinyGPT, chars: list[str], blob: dict[str, Any], path: Path, config: dict[str, Any], completed: int) -> None:
    torch.save({
        "model": model.state_dict(),
        "chars": chars,
        "dmodel": blob.get("dmodel", 768),
        "nlayer": blob.get("nlayer", 12),
        "nhead": blob.get("nhead", 16),
        "nkv": blob.get("nkv", 8),
        "total_steps": int(blob.get("total_steps", 0)) + completed,
        "stage_step": completed,
        "stage": "npc_boundary_research",
        "base_checkpoint": config["base"],
        "config": config,
        "data_class": "synthetic_technical_demo_not_game_canon",
        "production_ready": False,
    }, path)


def train_npc(config: TrainConfig) -> dict[str, Any]:
    config.validate()
    if config.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this configuration")
    if config.require_cuda and torch.device(config.device).type != "cuda":
        raise ValueError("require_cuda=true conflicts with a non-CUDA device")
    output = Path(config.output_dir)
    final_path = output / f"ckpt_{config.run_tag}.pt"
    best_path = output / f"ckpt_{config.run_tag}_best.pt"
    metrics_path = output / f"{config.run_tag}_metrics.json"
    if not config.smoke:
        existing = [str(path) for path in (final_path, best_path, metrics_path) if path.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite experiment artifacts: {existing}")
        output.mkdir(parents=True, exist_ok=True)
    if config.smoke:
        config = TrainConfig.from_dict({
            **asdict(config), "steps": 2, "batch": min(config.batch, 2),
            "eval_every": 1, "generation_limit": 1,
        })
    set_deterministic(config.seed)
    device = config.device
    model, blob = load_model_from_checkpoint(config.base, config.seq, device)
    chars = blob["chars"]
    stoi = {char: index for index, char in enumerate(chars)}
    train_tasks = read_jsonl(config.train_data)
    val_tasks = read_jsonl(config.val_data)
    train_encoded = encode_tasks(train_tasks, chars, config.seq)
    val_encoded = encode_tasks(val_tasks, chars, config.seq)
    if config.corpus_mode == "legacy":
        corpus, corpus_sha256 = load_legacy_corpus(config.cache_dir)
    else:
        corpus, corpus_sha256 = load_corpus(config.cache_dir)
    ids = make_ids(corpus, stoi)
    n_val = max(1, len(ids) // 40)
    train_ids, val_ids = ids[:-n_val], ids[-n_val:]
    del corpus, ids
    if len(train_ids) <= config.seq + 1:
        raise ValueError("Training corpus is too short")
    config_dict = asdict(config)
    config_dict.update({
        "corpus_sha256": corpus_sha256,
        "optimizer_state": "reinitialized",
        "selection": "validation task_valid, json_valid, then unweighted npc_val_loss",
        "auto_extend": False,
        "production_ready": False,
    })
    print("TRAIN_CONFIG " + json.dumps(config_dict, ensure_ascii=False), flush=True)
    print(f"TRAIN_DATA npc_train={len(train_encoded)} npc_validation={len(val_encoded)}", flush=True)
    rng = random.Random(config.seed + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, betas=(0.9, 0.95), weight_decay=0.1)
    device_type = torch.device(device).type
    scaler = torch.amp.GradScaler(enabled=(device_type == "cuda"))
    best_score = None
    best_step = 0
    best_checkpoint = config.base
    history = []
    completed = 0
    started = time.time()
    for step in range(1, config.steps + 1):
        lr = learning_rate_at(step, config.steps, config.lr, config.min_lr, config.warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if rng.random() < config.npc_ratio:
            x, y, weights = npc_batch(
                train_encoded, config.batch, config.seq, device, rng, config.start_weight, config.end_weight
            )
            kind = "npc"
        else:
            starts = torch.randint(0, len(train_ids) - config.seq - 1, (config.batch,))
            x = torch.stack([train_ids[start:start + config.seq] for start in starts]).to(device)
            y = torch.stack([train_ids[start + 1:start + config.seq + 1] for start in starts]).to(device)
            weights = torch.ones_like(y, dtype=torch.float32)
            kind = "general"
        model.train()
        with torch.amp.autocast(device_type=device_type, enabled=(device_type == "cuda")):
            logits, _ = model(x)
            loss = weighted_token_loss(logits.float(), y, weights)
        if not math.isfinite(float(loss.detach())):
            raise RuntimeError(f"step {step} produced non-finite loss")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        completed = step
        if step % 50 == 0 or config.smoke:
            print(f"TRAIN_STEP {step} batch={kind} loss={float(loss.detach()):.6f} grad={float(grad_norm):.4f} lr={lr:.9f}", flush=True)
        if step % config.eval_every == 0 or step == config.steps:
            npc_loss = evaluate_npc_loss(model, val_encoded, device, config.seq)
            general_loss = evaluate_general_subset(model, val_ids, config.seq, device)
            start = first_token_metrics(model, val_tasks, chars, device)
            generation = evaluate_generation(model, val_tasks, chars, device, config.generation_limit)
            record = {
                "step": step,
                "npc_val_loss_unweighted": npc_loss,
                "npc_val_ppl_unweighted": math.exp(npc_loss),
                "general_monitor_loss": general_loss,
                "general_monitor_ppl": math.exp(general_loss),
                "start_token": start,
                "generation": generation,
                "elapsed_seconds": round(time.time() - started, 1),
            }
            history.append(record)
            print("TRAIN_VAL " + json.dumps(record), flush=True)
            score = (generation["task_valid"], generation["json_valid"], -npc_loss)
            if best_score is None or score > best_score:
                best_score = score
                best_step = step
                best_checkpoint = str(best_path)
                if not config.smoke:
                    save_checkpoint(model, chars, blob, best_path, config_dict, completed)
    if config.smoke:
        print("TRAIN_SMOKE_OK files_written=0", flush=True)
        return {"status": "smoke_ok", "files_written": 0, "history": history}
    save_checkpoint(model, chars, blob, final_path, config_dict, completed)
    metrics = {
        "config": config_dict,
        "completed_steps": completed,
        "best_step": best_step,
        "best_checkpoint": best_checkpoint,
        "final_checkpoint": str(final_path),
        "history": history,
        "elapsed_seconds": round(time.time() - started, 1),
        "status": "completed_research_not_production",
        "production_ready": False,
    }
    with metrics_path.open("x", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("TRAIN_DONE " + json.dumps({key: value for key, value in metrics.items() if key != "history"}, ensure_ascii=False), flush=True)
    return metrics
