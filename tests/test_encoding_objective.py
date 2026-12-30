import random
import unittest

try:
    import torch

    from npc_tinygpt.data import build_datasets
    from npc_tinygpt.encoding import encode_tasks, npc_batch
    from npc_tinygpt.objective import npc_loss_weights, weighted_token_loss
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch extra is not installed")
class EncodingObjectiveTests(unittest.TestCase):
    def test_encode_and_batch_align_completion_boundaries(self):
        task = build_datasets()[0][0]
        chars = sorted(set(task["full_text"]))
        encoded = encode_tasks([task], chars)
        item = encoded[0]
        self.assertEqual(item.prompt_length, len(task["prompt"]))
        self.assertEqual(sum(target >= 0 for target in item.targets), len(task["completion"]))
        _, targets, weights = npc_batch(encoded, 1, 256, "cpu", random.Random(0), 8, 4)
        first = item.prompt_length - 1
        last = first + len(task["completion"]) - 1
        self.assertEqual(weights[0, first].item(), 8)
        self.assertEqual(weights[0, last].item(), 4)
        self.assertEqual(int((targets >= 0).sum()), len(task["completion"]))

    def test_rejects_mismatched_full_text_and_oov(self):
        task = build_datasets()[0][0]
        broken = dict(task, full_text="different")
        with self.assertRaises(ValueError):
            encode_tasks([broken], sorted(set(task["full_text"])))
        with self.assertRaises(ValueError):
            encode_tasks([task], ["a"])

    def test_weighted_loss_ignores_prompt_and_padding(self):
        logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]]])
        targets = torch.tensor([[0, 1, -100]])
        weights = torch.tensor([[3.0, 1.0, 100.0]])
        first = -torch.log_softmax(logits[0, 0], dim=-1)[0]
        second = -torch.log_softmax(logits[0, 1], dim=-1)[1]
        expected = (3 * first + second) / 4
        self.assertTrue(torch.allclose(weighted_token_loss(logits, targets, weights), expected))

    def test_rejects_fully_masked_or_noncontiguous_targets(self):
        with self.assertRaises(ValueError):
            weighted_token_loss(torch.zeros(1, 2, 3), torch.full((1, 2), -100), torch.ones(1, 2))
        targets = torch.tensor([[10, -100, 20, 30, 40, -100]])
        with self.assertRaises(ValueError):
            npc_loss_weights(targets, [3])


if __name__ == "__main__":
    unittest.main()
