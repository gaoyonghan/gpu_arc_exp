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
                            "lineage": "direct_score_classification",
                            "components": {
                                "loader": "huggingface_loader",
                                "preprocessor": "huggingface_preprocessor",
                                "predictor": "huggingface_predictor",
                                "postprocessor": "topk_postprocessor",
                            },
                        },
                        "Anzhc/Race-Classification-FairFace-YOLOv8": {
                            "task": "classification",
                            "lineage": "direct_score_classification",
                            "components": {
                                "loader": "ultralytics_loader",
                                "preprocessor": "identity_preprocessor",
                                "predictor": "ultralytics_predictor",
                                "postprocessor": "ultralytics_probs_topk_postprocessor",
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            ahmed = load_model_record("Ahmed9275/Vit-Cifar100", project)
            anzhc = load_model_record("Anzhc/Race-Classification-FairFace-YOLOv8", project)

            self.assertEqual(ahmed["lineage"], "direct_score_classification")
            self.assertEqual(anzhc["lineage"], "direct_score_classification")
            self.assertNotEqual(
                ahmed["components"]["loader"], anzhc["components"]["loader"]
            )
            self.assertEqual(
                ahmed["components"]["postprocessor"], "topk_postprocessor"
            )
            self.assertEqual(
                anzhc["components"]["postprocessor"], "ultralytics_probs_topk_postprocessor"
            )


if __name__ == "__main__":
    unittest.main()
