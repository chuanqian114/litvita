"""Character-level TinyGPT with RMSNorm, RoPE, GQA and SwiGLU."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope(dim: int, max_len: int, base: float = 10000.0, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    positions = torch.arange(max_len, device=device).float()
    freqs = torch.outer(positions, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    length = x.shape[1]
    cos = cos[:length][None, :, None, :]
    sin = sin[:length][None, :, None, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return self.weight * x * norm


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int, n_kv: int, ffn_mult: int = 4):
        super().__init__()
        if n_head % n_kv:
            raise ValueError("n_head must be divisible by n_kv")
        if d_model % n_head:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.n_kv = n_kv
        self.hd = d_model // n_head
        self.ln1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, n_head * self.hd, bias=False)
        self.wk = nn.Linear(d_model, n_kv * self.hd, bias=False)
        self.wv = nn.Linear(d_model, n_kv * self.hd, bias=False)
        self.wo = nn.Linear(n_head * self.hd, d_model, bias=False)
        self.ln2 = RMSNorm(d_model)
        hidden = ffn_mult * d_model
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        normalized = self.ln1(x)
        q = self.wq(normalized).view(batch, length, self.n_head, self.hd).transpose(1, 2)
        k = self.wk(normalized).view(batch, length, self.n_kv, self.hd).transpose(1, 2)
        v = self.wv(normalized).view(batch, length, self.n_kv, self.hd).transpose(1, 2)
        repeats = self.n_head // self.n_kv
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
        q = apply_rope(q.transpose(1, 2), cos, sin).transpose(1, 2)
        k = apply_rope(k.transpose(1, 2), cos, sin).transpose(1, 2)
        attention = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        attention = attention.masked_fill(~mask, float("-inf"))
        output = F.softmax(attention, dim=-1) @ v
        output = output.transpose(1, 2).contiguous().view(batch, length, -1)
        x = x + self.wo(output)
        normalized = self.ln2(x)
        return x + self.w2(F.silu(self.w1(normalized)) * self.w3(normalized))


class TinyGPT(nn.Module):
    def __init__(self, vocab: int, d_model: int = 512, n_layer: int = 8, n_head: int = 8, n_kv: int = 4, block: int = 256):
        super().__init__()
        if vocab < 2 or block < 1 or n_layer < 1:
            raise ValueError("vocab >= 2, block >= 1 and n_layer >= 1 are required")
        self.block = block
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_head, n_kv) for _ in range(n_layer)])
        self.lnf = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        cos, sin = precompute_rope(d_model // n_head, block)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if idx.ndim != 2 or idx.shape[1] < 1 or idx.shape[1] > self.block:
            raise ValueError(f"Expected [batch, 1..{self.block}] token IDs")
        _, length = idx.shape
        x = self.emb(idx)
        mask = torch.tril(torch.ones(length, length, device=idx.device, dtype=torch.bool))[None, None]
        for block in self.blocks:
            x = block(x, self.cos, self.sin, mask)
        logits = self.head(self.lnf(x))
        loss = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError("targets must have the same aligned shape as idx")
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, n: int, temperature: float = 0.8, top_k: int = 40) -> torch.Tensor:
        if temperature <= 0 or n < 0:
            raise ValueError("temperature must be positive and n non-negative")
        for _ in range(n):
            context = idx[:, -self.block:]
            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature
            if top_k:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx
