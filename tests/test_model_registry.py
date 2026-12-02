import json
import tempfile
import unittest
from pathlib import Path

from src.registry import load_model_record


class ModelRegistryTests(unittest.TestCase):
    def test_two_models_share_lineage_and_declare_components(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "registry").mkdir()
            (project / "registry" / "models.json").write_text(
                json.dumps(
                    {
                        "Ahmed9275/Vit-Cifar100": {
                            "task": "classification",
                            "lineage": "single_image_classifier",
                            "components": {
                                "loader": "huggingface_loader",
                                "processor": "huggingface_processor",
                                "predictor": "huggingface_predictor",
                                "decoder": "softmax_topk_decoder",
                            },
                            "cache_dir": "/tmp/ahmed",
                        },
                        "Anzhc/Race-Classification-FairFace-YOLOv8": {
                            "task": "classification",
                            "lineage": "single_image_classifier",
                            "components": {
                                "loader": "ultralytics_loader",
                                "processor": "identity_processor",
                                "predictor": "ultralytics_predictor",
                                "decoder": "ultralytics_probs_topk_decoder",
                            },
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
            self.assertNotEqual(
                ahmed["components"]["loader"], anzhc["components"]["loader"]
            )
            self.assertEqual(
                ahmed["components"]["decoder"], "softmax_topk_decoder"
            )
            self.assertEqual(
                anzhc["components"]["decoder"], "ultralytics_probs_topk_decoder"
            )


if __name__ == "__main__":
    unittest.main()
