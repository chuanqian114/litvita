"""Cached Project Gutenberg corpus loading with explicit legacy semantics."""

from __future__ import annotations

import hashlib
import re
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

DATA_IDS = [16, 55, 2591, 11339, 67098, 12, 236, 113, 271, 45, 1448, 500, 289]
NEW_BOOKS = [14838, 120, 74, 215, 514, 84, 1661, 1342, 2701, 98, 46, 1400]
DEFAULT_BOOK_IDS = DATA_IDS + NEW_BOOKS
START_RE = re.compile(r"^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*\*\*\*\*\s*$", re.MULTILINE)
END_RE = re.compile(r"^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*\*\*\*\*\s*$", re.MULTILINE)


def strip_gutenberg(text: str, strict: bool = True) -> str:
    """Apply one identical cleanup path to cached and newly downloaded books."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    start = START_RE.search(normalized)
    end = END_RE.search(normalized)
    if strict and (start is None or end is None):
        raise ValueError("Missing explicit Project Gutenberg START/END markers")
    if start is not None:
        normalized = normalized[start.end():]
        end = END_RE.search(normalized)
    if end is not None:
        normalized = normalized[:end.start()]
    return normalized.strip("\n")


def book_url(book_id: int) -> str:
    return f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"


def _download(book_id: int, target: Path, retries: int, timeout: float) -> None:
    partial = target.with_suffix(".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(book_url(book_id), timeout=timeout) as response:
                payload = response.read()
            if len(payload) <= 20000:
                raise ValueError(f"pg{book_id} is unexpectedly small: {len(payload)} bytes")
            partial.write_bytes(payload)
            partial.replace(target)
            return
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def load_book(book_id: int, cache_dir: str | Path = "data/corpus", retries: int = 3, timeout: float = 30) -> str:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"pg{book_id}.txt"
    if not target.exists() or target.stat().st_size <= 20000:
        _download(book_id, target, retries, timeout)
    text = target.read_text(encoding="utf-8", errors="ignore")
    return strip_gutenberg(text)


def load_corpus(cache_dir: str | Path = "data/corpus", book_ids: Sequence[int] = DEFAULT_BOOK_IDS) -> tuple[str, str]:
    """Return uniformly cleaned text and its SHA256 for experiment manifests."""
    parts = [load_book(book_id, cache_dir) for book_id in book_ids]
    corpus = "\n".join(parts)
    digest = hashlib.sha256(corpus.encode("utf-8")).hexdigest()
    return corpus, digest


def load_legacy_corpus(cache_dir: str | Path = "data") -> tuple[str, str]:
    """Reproduce historical cache-dependent behavior for old-checkpoint comparisons only.

    Base books are cleaned on every read. Cached NEW_BOOKS files are returned raw,
    while newly downloaded NEW_BOOKS files are cleaned. A manifest hash is mandatory
    because the result depends on how the cache was originally populated.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for book_id in DATA_IDS:
        target = cache / f"pg{book_id}.txt"
        if not target.exists():
            urllib.request.urlretrieve(book_url(book_id), target)
        text = target.read_text(encoding="utf-8", errors="ignore")
        head = text.find("*** START")
        if head >= 0:
            text = text[head + 20:]
        tail = text.find("*** END")
        if tail > 0:
            text = text[:tail]
        parts.append(text)
    for book_id in NEW_BOOKS:
        target = cache / f"pg{book_id}.txt"
        cached = target.exists() and target.stat().st_size > 20000
        if not cached:
            urllib.request.urlretrieve(book_url(book_id), target)
        text = target.read_text(encoding="utf-8", errors="ignore")
        if not cached:
            head = text.find("*** START")
            if head >= 0:
                text = text[head + 20:]
            tail = text.find("*** END")
            if tail > 0:
                text = text[:tail]
        parts.append(text)
    corpus = "\n".join(parts[:len(DATA_IDS)]) + "".join(parts[len(DATA_IDS):])
    return corpus, hashlib.sha256(corpus.encode("utf-8")).hexdigest()


def make_ids(text: str, stoi: dict[str, int]) -> torch.Tensor:
    import torch

    return torch.tensor([stoi[char] for char in text if char in stoi], dtype=torch.long)
