import json
import tempfile
import unittest
from pathlib import Path

from npc_tinygpt.contracts import (
    batch_duplicate_count,
    make_engine_preview,
    parse_generated,
    validate_against_task,
    validate_npc,
)
from npc_tinygpt.data import (
    build_datasets,
    compact,
    read_jsonl,
    region_labels,
    write_jsonl,
)


class DataContractTests(unittest.TestCase):
    def test_dataset_shape_split_and_determinism(self):
        train, validation, test = build_datasets()
        self.assertEqual((len(train), len(validation), len(test)), (512, 64, 12))
        self.assertEqual(region_labels(test), ["Market"])
        self.assertNotIn("Market", region_labels(train + validation))
        self.assertEqual(build_datasets(), (train, validation, test))
        self.assertLessEqual(max(len(row["full_text"]) for row in train + validation + test), 256)

    def test_seen_regions_are_not_mislabeled_as_market(self):
        _, validation, _ = build_datasets()
        self.assertEqual(region_labels(validation[:12]), ["Forest", "Harbor"])

    def test_jsonl_roundtrip_and_overwrite_protection(self):
        task = build_datasets()[0][0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.jsonl"
            write_jsonl(path, [task])
            self.assertEqual(read_jsonl(path), [task])
            with self.assertRaises(FileExistsError):
                write_jsonl(path, [task])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), task)

    def test_all_reference_npcs_satisfy_schema(self):
        for task in [row for split in build_datasets() for row in split]:
            self.assertEqual(validate_npc(task["npc"]), [], task["npc"]["id"])

    def test_contract_and_hard_constraints(self):
        task = build_datasets()[0][0]
        npc = task["npc"]
        self.assertEqual(validate_npc(npc), [])
        self.assertEqual(validate_against_task(npc, task), [])
        broken = dict(npc, asset="not_in_catalog")
        self.assertIn("asset_not_in_catalog", validate_npc(broken))
        wrong = dict(npc, trait="bold" if npc["trait"] != "bold" else "calm")
        self.assertIn("task_constraint_mismatch:trait", validate_against_task(wrong, task))

    def test_parser_rejects_noise_and_broken_json(self):
        npc = build_datasets()[0][0]["npc"]
        encoded = compact(npc)
        self.assertEqual(parse_generated(encoded), (npc, []))
        self.assertIn("non_json_prefix", parse_generated("noise" + encoded)[1])
        self.assertIn("non_json_suffix", parse_generated(encoded + "trailing")[1])
        self.assertTrue(parse_generated("{broken")[1][0].startswith("json_decode:"))

    def test_preview_is_read_only_and_rejects_invalid(self):
        task = build_datasets()[0][0]
        valid = {"npc": task["npc"], "errors": [], "prompt": task["prompt"]}
        invalid = {"npc": None, "errors": ["no_valid_npc"], "prompt": "bad"}
        preview = make_engine_preview([valid, invalid])
        self.assertEqual(len(preview["staged"]), 1)
        self.assertEqual(len(preview["rejected"]), 1)
        self.assertFalse(preview["engine_commit"])
        self.assertFalse(preview["game_canon"])
        self.assertEqual(batch_duplicate_count([valid, valid]), 1)
        schema_valid_with_mismatch = {"npc": task["npc"], "schema_valid": True, "errors": ["task_constraint_mismatch:trait"]}
        schema_valid_other = {"npc": {**task["npc"], "id": "N9999"}, "schema_valid": True, "errors": []}
        self.assertEqual(batch_duplicate_count([schema_valid_with_mismatch, schema_valid_other]), 1)
        self.assertEqual(batch_duplicate_count([schema_valid_with_mismatch, schema_valid_other], "id"), 0)
        self.assertEqual(batch_duplicate_count([valid, valid], "id"), 1)
        with self.assertRaises(ValueError):
            batch_duplicate_count([valid], "region")


if __name__ == "__main__":
    unittest.main()
