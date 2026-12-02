import json
import tempfile
import unittest
from pathlib import Path

from src.registry import load_model_record


class ModelRegistryTests(unittest.TestCase):
    def test_two_single_image_classifiers_use_registered_adapters(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "registry").mkdir()
            (project / "registry" / "models.json").write_text(
                json.dumps(
                    {
                        "Ahmed9275/Vit-Cifar100": {
                            "task": "classification",
                            "lineage": "single_image_classifier",
                            "adapter": "huggingface_image_classification",
                            "cache_dir": "/tmp/ahmed",
                        },
                        "Anzhc/Race-Classification-FairFace-YOLOv8": {
                            "task": "classification",
                            "lineage": "single_image_classifier",
                            "adapter": "ultralytics_image_classification",
                            "weight_path": "/tmp/anzhc.pt",
                        },
                    }
                ),
                encoding="utf-8",
            )

            ahmed = load_model_record("Ahmed9275/Vit-Cifar100", project)
            anzhc = load_model_record("Anzhc/Race-Classification-FairFace-YOLOv8", project)

            self.assertEqual(ahmed["lineage"], "single_image_classifier")
            self.assertEqual(anzhc["lineage"], "single_image_classifier")
            self.assertNotEqual(ahmed["adapter"], anzhc["adapter"])


if __name__ == "__main__":
    unittest.main()
