import unittest

from part2 import sparse_finetune
from part2.dense_finetune import save_loss_chart


class TestSparseFinetune(unittest.TestCase):
    def test_uses_same_split_helpers_as_dense(self):
        # sparse fine-tuning must reuse the dense Train-only safety check and pair builder
        self.assertEqual(sparse_finetune.check_train_only.__module__, "part2.dense_finetune")
        with self.assertRaises(ValueError):
            sparse_finetune.check_train_only(["2001"])

    def test_loss_chart_custom_label(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            save_loss_chart([{"step": 1, "epoch": 0.5, "train_loss": 2.0, "val_loss": "", "val_ndcg@10": ""},
                             {"step": 2, "epoch": 1.0, "train_loss": "", "val_loss": 1.5, "val_ndcg@10": 0.4}],
                            d, ylabel="SpladeLoss")
            self.assertTrue((Path(d) / "loss_chart.png").exists())
            self.assertIn("1.5", (Path(d) / "loss_history.csv").read_text())


if __name__ == "__main__":
    unittest.main()
