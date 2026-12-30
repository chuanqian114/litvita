"""Deterministic fictional NPC data and JSONL I/O; no production game canon."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DATA_CLASS = "synthetic_technical_demo_not_game_canon"
LORE = {
    "Harbor": {"lore_id": "LH", "faction": "Guild", "asset": "harbor_a", "roles": ["fisher", "trader"]},
    "Forest": {"lore_id": "LF", "faction": "Circle", "asset": "forest_a", "roles": ["herbalist", "scout"]},
    "Market": {"lore_id": "LM", "faction": "Cartel", "asset": "market_a", "roles": ["smith", "merchant"]},
}
NAMES = ["Alda", "Bram", "Caro", "Dain", "Elsa", "Fenn", "Gala", "Hale", "Ivo", "Jora", "Kell", "Lina"]
TRAITS = ["calm", "bold", "patient", "wry", "cautious", "proud"]
Task = dict[str, Any]


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def make_npc(index: int, region: str, role: str, name: str | None = None, trait: str | None = None) -> dict[str, Any]:
    lore = LORE[region]
    if role not in lore["roles"]:
        raise ValueError(f"Invalid region/role pair: {region}/{role}")
    return {
        "v": 1,
        "lv": 1,
        "id": f"N{index:04d}",
        "name": name or NAMES[index % len(NAMES)],
        "region": region,
        "faction": lore["faction"],
        "role": role,
        "trait": trait or TRAITS[index % len(TRAITS)],
        "lore": [lore["lore_id"]],
        "asset": lore["asset"],
    }


def make_task(index: int, region: str, role: str, split: str) -> Task:
    npc = make_npc(index, region, role)
    prompt = (
        f"TASK=npc\nLORE=1,{npc['lore'][0]},{region},{npc['faction']},{npc['asset']}\n"
        f"INPUT={npc['id']},{npc['name']},{role},{npc['trait']}\nOUT\n"
    )
    completion = compact(npc)
    return {
        "data_class": DATA_CLASS,
        "split": split,
        "prompt": prompt,
        "completion": completion,
        "npc": npc,
        "full_text": prompt + completion,
    }


def build_datasets() -> tuple[list[Task], list[Task], list[Task]]:
    """Reproduce the S11/S12 512/64/12 technical demonstration split."""
    rng = random.Random(3110)
    train = []
    for index in range(512):
        region = "Harbor" if index % 2 == 0 else "Forest"
        train.append(make_task(index, region, rng.choice(LORE[region]["roles"]), "train"))
    validation = []
    for index in range(10000, 10064):
        region = "Harbor" if index % 2 == 0 else "Forest"
        validation.append(make_task(index, region, LORE[region]["roles"][index % 2], "validation"))
    test = [make_task(index, "Market", LORE["Market"]["roles"][index % 2], "test") for index in range(20000, 20012)]
    for task in train + validation + test:
        if len(task["full_text"]) > 256:
            raise ValueError(f"Task exceeds the 256-character context: {len(task['full_text'])}")
    return train, validation, test


def read_jsonl(path: str | Path) -> list[Task]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Task], overwrite: bool = False) -> None:
    target = Path(path)
    mode = "w" if overwrite else "x"
    with target.open(mode, encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def region_labels(tasks: Iterable[Task]) -> list[str]:
    """Derive evaluation labels from data instead of hard-coding a test region."""
    labels = sorted({str(task["npc"]["region"]) for task in tasks})
    if not labels:
        raise ValueError("At least one task region is required")
    return labels


def write_demo_dataset(out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    train, validation, test = build_datasets()
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "validation.jsonl", validation)
    write_jsonl(out / "test.jsonl", test)
    manifest = {
        "data_class": DATA_CLASS,
        "lore_version": 1,
        "train": len(train),
        "validation": len(validation),
        "test": len(test),
        "test_regions": region_labels(test),
        "max_chars": max(len(row["full_text"]) for row in train + validation + test),
        "seed": 3110,
        "production_ready": False,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
