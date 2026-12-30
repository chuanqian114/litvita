import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch

    from npc_tinygpt.data import build_datasets
    from npc_tinygpt.evaluation import evaluate_corrected, evaluate_npc_dataset, paired_bootstrap
    from npc_tinygpt.language import complete_sentence_prefix, metrics
    from npc_tinygpt.model import TinyGPT
    from npc_tinygpt.training import load_model_from_checkpoint
except ModuleNotFoundError:
    torch = None


class FakeModel:
    training = False
    block = 256

    def eval(self):
        return self


@unittest.skipIf(torch is None, "PyTorch extra is not installed")
class ModelEvaluationTests(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(7)
        return TinyGPT(vocab=16, d_model=16, n_layer=1, n_head=4, n_kv=2, block=8)

    def test_forward_generation_and_checkpoint_roundtrip(self):
        model = self.make_model()
        ids = torch.randint(0, 16, (2, 8))
        logits, loss = model(ids, ids)
        self.assertEqual(logits.shape, (2, 8, 16))
        self.assertTrue(torch.isfinite(loss))
        first = model.generate(ids[:, :2], 3, temperature=1.0, top_k=1)
        second = model.generate(ids[:, :2], 3, temperature=1.0, top_k=1)
        self.assertTrue(torch.equal(first, second))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.pt"
            chars = list("abcdefghijklmnop")
            torch.save({"model": model.state_dict(), "chars": chars, "dmodel": 16, "nlayer": 1, "nhead": 4, "nkv": 2}, path)
            restored, blob = load_model_from_checkpoint(path, 8, "cpu")
            self.assertEqual(blob["chars"], chars)
            self.assertEqual(sum(p.numel() for p in restored.parameters()), sum(p.numel() for p in model.parameters()))

    def test_corrected_validation_covers_tail_and_bootstrap_direction(self):
        model = self.make_model()
        result = evaluate_corrected(model, torch.arange(10) % 16, seq=4, device="cpu", eval_batch=1)
        self.assertEqual(result["token_count"], 9)
        self.assertEqual(result["block_count"], 3)
        baseline = {"block_nlls": [1.0, 2.0], "block_tokens": [4, 4]}
        candidate = {"block_nlls": [0.5, 1.5], "block_tokens": [4, 4]}
        comparison = paired_bootstrap(baseline, candidate, n_boot=100)
        self.assertLess(comparison["mean_diff"], 0)
        self.assertEqual(comparison["interpretation"], "candidate_significantly_better")

    def test_evaluation_derives_regions_from_actual_data(self):
        _, validation, _ = build_datasets()
        tasks = validation[:4]

        def fake_generate(model, prompt, chars, device, max_new=176):
            task = next(item for item in tasks if item["prompt"] == prompt)
            return task["completion"], task["npc"], []

        with patch("npc_tinygpt.evaluation.generate_json", side_effect=fake_generate):
            output = evaluate_npc_dataset(FakeModel(), tasks, [], "cpu")
        self.assertEqual(output["summary"]["test_regions"], ["Forest", "Harbor"])
        self.assertEqual(output["summary"]["task_valid"], 4)
        self.assertEqual(output["summary"]["region_label"], "derived_from_data")

    def test_language_checks_are_technical_not_semantic(self):
        self.assertEqual(complete_sentence_prefix("One sentence. incomplete"), "One sentence.")
        self.assertEqual(complete_sentence_prefix("incomplete"), "")
        self.assertIn("basic_technical_pass", metrics("A small technical sample with enough words to inspect here."))


if __name__ == "__main__":
    unittest.main()
