import tempfile
import unittest
from pathlib import Path

from src.evaluation.classification.benchmarks.imagenet1k import ImageNet1KAdapter
from src.evaluation.classification.metrics import top_k_accuracy


class ClassificationEvaluationTests(unittest.TestCase):
    def test_top_k_accuracy_uses_canonical_ids(self):
        targets = {"sample-a": 2, "sample-b": 7, "not-predicted": 1}
        predictions = {
            "sample-a": [{"class_id": 2}, {"class_id": 3}],
            "sample-b": [{"class_id": 4}, {"class_id": 7}],
        }
        top1, scored = top_k_accuracy(targets, predictions, 1)
        top5, _ = top_k_accuracy(targets, predictions, 5)
        self.assertEqual(scored, 2)
        self.assertEqual(top1, 0.5)
        self.assertEqual(top5, 1.0)

    def test_imagenet_adapter_maps_synsets_to_class_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / "labels.csv"
            synsets = root / "synsets.txt"
            labels.write_text("ImageId,PredictionString\nimg-1,n0002 dog\n", encoding="utf-8")
            synsets.write_text("n0001 first\nn0002 second\n", encoding="utf-8")
            adapter = ImageNet1KAdapter({"labels_csv": labels, "synset_mapping": synsets})
            self.assertEqual(adapter.load_targets(), {"img-1": 1})


if __name__ == "__main__":
    unittest.main()
