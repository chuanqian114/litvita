import json
import tempfile
import unittest
from pathlib import Path

from npc_tinygpt.cli import build_parser, labeled_checkpoint, main


class CLITests(unittest.TestCase):
    def test_checkpoint_label_and_region_option(self):
        self.assertEqual(labeled_checkpoint("s12=runs/model.pt"), ("s12", "runs/model.pt"))
        args = build_parser().parse_args([
            "evaluate-npc", "--checkpoint", "model.pt", "--data", "tasks.jsonl",
            "--output", "predictions.json", "--region-label", "seen-validation",
        ])
        self.assertEqual(args.region_label, "seen-validation")

    def test_demo_data_command_and_refusal_to_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "demo"
            main(["demo-data", "--out-dir", str(output)])
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["test_regions"], ["Market"])
            self.assertFalse(manifest["production_ready"])
            with self.assertRaises(FileExistsError):
                main(["demo-data", "--out-dir", str(output)])


if __name__ == "__main__":
    unittest.main()
