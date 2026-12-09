import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.evaluation.detection.evaluator import evaluate as evaluate_detection
from src.evaluation.registry import EVALUATORS
from src.registry import LINEAGES, load_model_record
from src.runtime import BACKENDS, create_backend


ROOT = Path(__file__).resolve().parents[1]


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_without_duplicate_keys(path):
    return json.loads(path.read_text(), object_pairs_hook=_reject_duplicate_keys)


class SharedTaskRoutingTests(unittest.TestCase):
    def test_registry_combines_classification_and_detection_records(self):
        records = _load_json_without_duplicate_keys(ROOT / "registry/model_registry.json")
        tasks = [record["task"] for record in records.values()]
        self.assertEqual(len(records), 187)
        self.assertEqual(tasks.count("classification"), 126)
        self.assertEqual(tasks.count("detection"), 61)

    def test_model_records_keep_task_specific_recipe_shape(self):
        classification = load_model_record("Ahmed9275/Vit-Cifar100", ROOT)
        detection = load_model_record("facebook/detr-resnet-50", ROOT)

        self.assertEqual(classification["task"], "classification")
        self.assertTrue(classification["components"]["network"])
        self.assertEqual(detection["task"], "detection")
        self.assertEqual(detection["lineage"], "query_box_detection")
        self.assertEqual(detection["components"]["loader"], "detr_encoder_decoder")
        self.assertTrue(detection["preprocess"])

    def test_shared_entrypoints_register_both_tasks(self):
        from run_inference import PIPELINES

        self.assertEqual(set(PIPELINES), {"classification", "detection"})
        self.assertIs(EVALUATORS["detection"], evaluate_detection)
        self.assertTrue({
            "direct_score_classification",
            "multiscale_detection",
            "query_box_detection",
            "prompt_conditioned_detection",
            "shared_image_template_boxes",
            "geometry_detection",
        } <= set(LINEAGES))

    def test_runtime_registry_has_lazy_onnx_backend(self):
        self.assertEqual(set(BACKENDS), {"torch", "onnxruntime"})
        backend = create_backend({"backend": "onnxruntime", "device": "cpu"})
        self.assertEqual(backend.device_type, "cpu")
        self.assertTrue(callable(backend.open_session))

    def test_every_detection_record_resolves_to_a_matching_recipe(self):
        records = _load_json_without_duplicate_keys(ROOT / "registry/model_registry.json")
        detection = {
            model_id: record for model_id, record in records.items()
            if record["task"] == "detection"
        }

        self.assertEqual(len(detection), 61)
        for model_id, record in detection.items():
            with self.subTest(model_id=model_id):
                self.assertIn(record["lineage"], LINEAGES)
                recipe_path = ROOT / "registry" / record["recipe"]
                self.assertTrue(recipe_path.is_file(), (model_id, recipe_path))
                resolved = load_model_record(model_id, ROOT)
                self.assertEqual(resolved["model_id"], model_id)
                self.assertEqual(resolved["task"], "detection")
                self.assertEqual(resolved["lineage"], record["lineage"])
                self.assertTrue(resolved.get("preprocess"), model_id)

    def test_onnx_cpu_backend_requires_cpu_provider(self):
        from src.runtime.onnx_backend import OnnxBackend

        opened = []
        with patch(
            "src.lineages.detection.components.loaders.open_onnx_session",
            side_effect=lambda path, providers, **kwargs: opened.append(
                (path, providers, kwargs)
            ) or "session",
        ):
            self.assertEqual(OnnxBackend({"device": "cpu"}).open_session("graph.onnx"), "session")

        self.assertEqual(opened, [(
            "graph.onnx",
            ["CPUExecutionProvider"],
            {"required_provider": "CPUExecutionProvider"},
        )])

    def test_onnx_gpu_backend_errors_when_no_gpu_provider_is_available(self):
        from src.runtime.onnx_backend import OnnxBackend

        fake_ort = SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
        with patch.dict("sys.modules", {"onnxruntime": fake_ort}):
            with self.assertRaisesRegex(RuntimeError, "no MACA or CUDA provider"):
                OnnxBackend({"device": "cuda:0"}).open_session("graph.onnx")

    def test_onnx_gpu_backend_prefers_maca_provider_when_available(self):
        from src.runtime.onnx_backend import OnnxBackend

        fake_ort = SimpleNamespace(get_available_providers=lambda: [
            "CPUExecutionProvider", "MACAExecutionProvider", "CUDAExecutionProvider"
        ])
        opened = []
        with patch.dict("sys.modules", {"onnxruntime": fake_ort}), patch(
            "src.lineages.detection.components.loaders.open_onnx_session",
            side_effect=lambda path, providers, **kwargs: opened.append(
                (path, providers, kwargs)
            ) or "session",
        ):
            self.assertEqual(OnnxBackend({"device": "cuda:2"}).open_session("graph.onnx"), "session")

        self.assertEqual(opened, [(
            "graph.onnx",
            [("MACAExecutionProvider", {"device_id": 2})],
            {"required_provider": "MACAExecutionProvider"},
        )])


if __name__ == "__main__":
    unittest.main()
