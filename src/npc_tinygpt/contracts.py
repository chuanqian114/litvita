"""Schema, lore and engine-preview contracts; no direct engine mutations."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from .data import LORE, compact

REQUIRED = ["v", "lv", "id", "name", "region", "faction", "role", "trait", "lore", "asset"]
TRAITS = {"calm", "bold", "patient", "wry", "cautious", "proud"}


def parse_generated(text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Accept exactly one JSON object with only whitespace around it."""
    start = text.find("{")
    if start < 0:
        return None, ["no_json_object"]
    if text[:start].strip():
        return None, ["non_json_prefix"]
    try:
        value, end = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        return None, ["json_decode:" + str(exc)]
    if not isinstance(value, dict):
        return None, ["json_root_not_object"]
    errors = [] if not text[start + end:].strip() else ["non_json_suffix"]
    return value, errors


def validate_npc(npc: Any, lore_catalog: dict[str, Any] | None = None) -> list[str]:
    catalog = LORE if lore_catalog is None else lore_catalog
    if not isinstance(npc, dict):
        return ["npc_not_object"]
    errors = []
    for key in REQUIRED:
        if key not in npc:
            errors.append("missing:" + key)
    if errors:
        return errors
    if npc["v"] != 1 or npc["lv"] != 1:
        errors.append("unsupported_schema_or_lore_version")
    # Dataset splits intentionally use five-digit IDs (for example N10000).
    if not re.fullmatch(r"N[0-9]{4,}", str(npc["id"])):
        errors.append("invalid_npc_id")
    if not isinstance(npc["name"], str) or not npc["name"].strip():
        errors.append("invalid_name")
    lore = catalog.get(npc["region"])
    if lore is None:
        errors.append("unknown_region")
        return errors
    if npc["faction"] != lore["faction"]:
        errors.append("faction_lore_mismatch")
    if npc["role"] not in lore["roles"]:
        errors.append("role_lore_mismatch")
    if npc["lore"] != [lore["lore_id"]]:
        errors.append("lore_reference_mismatch")
    if npc["asset"] != lore["asset"]:
        errors.append("asset_not_in_catalog")
    if npc["trait"] not in TRAITS:
        errors.append("unknown_trait")
    return errors


def validate_against_task(npc: Any, task: dict[str, Any], lore_catalog: dict[str, Any] | None = None) -> list[str]:
    errors = validate_npc(npc, lore_catalog)
    if not isinstance(npc, dict):
        return errors
    expected = task["npc"]
    for key in REQUIRED:
        if npc.get(key) != expected[key]:
            errors.append("task_constraint_mismatch:" + key)
    return sorted(set(errors))


def make_engine_preview(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Create an engine-neutral staging preview; never commit to an engine."""
    staged = []
    rejected = []
    for item in results:
        if not item["errors"] and item["npc"] is not None:
            npc = item["npc"]
            staged.append({"npc_id": npc["id"], "region": npc["region"], "asset_id": npc["asset"], "payload": npc})
        else:
            rejected.append({"prompt": item["prompt"], "errors": item["errors"]})
    return {
        "mode": "preview_only",
        "engine_adapter": "unconfigured",
        "engine_commit": False,
        "game_canon": False,
        "staged": staged,
        "rejected": rejected,
    }


def batch_duplicate_count(results: list[dict[str, Any]], field: str = "name") -> int:
    """Count duplicates among schema-valid NPCs, even when task constraints fail."""
    if field not in {"name", "id"}:
        raise ValueError("duplicate field must be name or id")
    values = [
        item["npc"][field]
        for item in results
        if item.get("npc") and item.get("schema_valid", not item.get("errors"))
    ]
    return sum(count - 1 for count in Counter(values).values() if count > 1)


def canonical_json(npc: dict[str, Any]) -> str:
    return compact(npc)
