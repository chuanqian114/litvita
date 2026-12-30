import unittest

try:
    import torch

    from npc_tinygpt.training import TrainConfig, learning_rate_at
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch extra is not installed")
class TrainingConfigTests(unittest.TestCase):
    def test_minimal_cpu_config_is_valid(self):
        config = TrainConfig(base="base.pt", train_data="train.jsonl", val_data="val.jsonl", device="cpu", require_cuda=False)
        config.validate()
        self.assertEqual(config.steps, 600)

    def test_unknown_fields_and_unsafe_run_tags_are_rejected(self):
        with self.assertRaises(ValueError):
            TrainConfig.from_dict({"base": "b", "train_data": "t", "val_data": "v", "typo": 1})
        config = TrainConfig(base="b", train_data="t", val_data="v", run_tag="../escape")
        with self.assertRaises(ValueError):
            config.validate()

    def test_learning_rate_warmup_and_final_minimum(self):
        self.assertAlmostEqual(learning_rate_at(1, 100, 1e-3, 1e-5, 10), 1e-4)
        self.assertAlmostEqual(learning_rate_at(100, 100, 1e-3, 1e-5, 10), 1e-5)
        self.assertAlmostEqual(learning_rate_at(0, 100, 1e-3, 1e-5, 0), 1e-3)
        self.assertLess(learning_rate_at(100, 100, 1e-3, 1e-5, 0), learning_rate_at(1, 100, 1e-3, 1e-5, 0))


if __name__ == "__main__":
    unittest.main()
