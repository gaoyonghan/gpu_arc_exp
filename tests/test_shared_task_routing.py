import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.evaluation.detection.evaluator import evaluate as evaluate_detection
from src.evaluation.registry import EVALUATORS
from src.lineages.classification.components.postprocessors import build_postprocessor
from src.registry import LINEAGES, load_model_record
from src.runtime import BACKENDS, create_backend
from run_inference import PIPELINES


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
    def test_shared_inference_config_has_no_task_specific_postprocess_controls(self):
        config = _load_json_without_duplicate_keys(ROOT / "configs/inference.json")
        self.assertEqual(set(config), {"model_id", "model_path", "input", "runtime", "output"})
        self.assertEqual(set(config["runtime"]), {"backend", "device", "batch_size"})

    def test_classification_topk_is_bound_from_model_json(self):
        import torch

        processor = build_postprocessor([{"type": "topk"}])
        predictions = processor(torch.arange(8, dtype=torch.float32).reshape(1, 8))
        self.assertEqual([row["class_id"] for row in predictions[0]], [7, 6, 5, 4, 3])

        binary = build_postprocessor([{"type": "rank_binary_threshold"}])
        ranked = binary(torch.tensor([[0.8, 0.2]]))
        self.assertEqual([row["class_id"] for row in ranked[0]], [0, 1])

        heads = build_postprocessor([{"type": "topk_per_head"}])
        ranked_heads = heads({"age": torch.arange(8).reshape(1, 8)})
        self.assertEqual([row["class_id"] for row in ranked_heads[0]["age"]], [7, 6, 5, 4, 3])

        for model_id, expected in {
            "dima806/medicinal_plants_image_detection": 52,
            "ibombonato/vit-age-classifier": 1,
        }.items():
            record = load_model_record(model_id, ROOT)
            operation, = [step for step in record["components"]["postprocess"] if step["type"] == "topk"]
            self.assertEqual(operation["kwargs"]["k"], expected)

        records = _load_json_without_duplicate_keys(ROOT / "registry/model_registry.json")
        for model_id, record in records.items():
            if record["task"] != "classification":
                continue
            with self.subTest(model_id=model_id):
                components = load_model_record(model_id, ROOT)["components"]
                build_postprocessor(components["postprocess"])

    def test_detection_config_owns_static_thresholds_and_input_prompts(self):
        records = _load_json_without_duplicate_keys(ROOT / "registry/model_registry.json")
        for model_id, record in records.items():
            if record["task"] != "detection":
                continue
            with self.subTest(model_id=model_id):
                steps = load_model_record(model_id, ROOT)["components"]["postprocess"]
                self.assertFalse(any("request_key" in step.get("kwargs", {}) for step in steps))

        record = load_model_record("allenai/WildDet3D", ROOT)
        names, = [step for step in record["components"]["postprocess"] if step["type"] == "class_names"]
        self.assertEqual(names["kwargs"]["source"], "input")

    def test_registry_combines_classification_and_detection_records(self):
        records = _load_json_without_duplicate_keys(ROOT / "registry/model_registry.json")
        self.assertEqual({record["task"] for record in records.values()}, set(PIPELINES))
        self.assertGreaterEqual(sum(r["task"] == "classification" for r in records.values()), 371)
        for task in PIPELINES:
            with self.subTest(task=task):
                registered = [record["recipe"] for record in records.values() if record["task"] == task]
                recipes = [path.relative_to(ROOT / "registry").as_posix()
                           for path in (ROOT / "registry" / task).rglob("model.json")]
                self.assertCountEqual(registered, recipes)

    def test_model_records_keep_task_specific_recipe_shape(self):
        classification = load_model_record("Ahmed9275/Vit-Cifar100", ROOT)
        detection = load_model_record("facebook/detr-resnet-50", ROOT)

        self.assertEqual(classification["task"], "classification")
        self.assertTrue(classification["components"]["network"])
        self.assertEqual(detection["task"], "detection")
        self.assertEqual(detection["lineage"], "query_set_detection")
        self.assertEqual(detection["components"]["network"]["type"], "hf_detector")
        self.assertTrue(detection["components"]["preprocess"])

    def test_shared_entrypoints_register_both_tasks(self):
        self.assertEqual(set(PIPELINES), {"classification", "detection"})
        self.assertIs(EVALUATORS["detection"], evaluate_detection)
        self.assertTrue({
            "direct_score_classification",
            "dense_prediction",
            "query_set_detection",
            "sequence_grounding",
            "three_d_detection",
        } <= set(LINEAGES))

    def test_runtime_registry_has_onnx_backend(self):
        self.assertEqual(set(BACKENDS), {"torch", "onnx"})
        ort = SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
        with patch.dict("sys.modules", {"onnxruntime": ort}):
            backend = create_backend({"backend": "onnx", "device": "cpu"})
        self.assertEqual(backend.device, "cpu")
        self.assertTrue(callable(backend.load_session))

    def test_every_detection_record_resolves_to_a_matching_recipe(self):
        records = _load_json_without_duplicate_keys(ROOT / "registry/model_registry.json")
        detection = {
            model_id: record for model_id, record in records.items()
            if record["task"] == "detection"
        }

        self.assertEqual(len(detection), 84)
        for model_id, record in detection.items():
            with self.subTest(model_id=model_id):
                self.assertIn(record["lineage"], LINEAGES)
                recipe_path = ROOT / "registry" / record["recipe"]
                self.assertTrue(recipe_path.is_file(), (model_id, recipe_path))
                resolved = load_model_record(model_id, ROOT)
                self.assertEqual(resolved["model_id"], model_id)
                self.assertEqual(resolved["task"], "detection")
                self.assertEqual(resolved["lineage"], record["lineage"])
                self.assertTrue(resolved["components"]["preprocess"], model_id)

    def test_onnx_cpu_backend_requires_cpu_provider(self):
        ort = Mock()
        ort.get_available_providers.return_value = ["CPUExecutionProvider"]
        session = ort.InferenceSession.return_value
        session.get_providers.return_value = ["CPUExecutionProvider"]
        with patch.dict("sys.modules", {"onnxruntime": ort}):
            runtime = create_backend({"backend": "onnx", "device": "cpu"})
            self.assertIs(runtime.load_session("graph.onnx"), session)
        ort.InferenceSession.assert_called_once_with(
            "graph.onnx", sess_options=ort.SessionOptions.return_value, providers=["CPUExecutionProvider"]
        )
        session.disable_fallback.assert_called_once_with()

    def test_onnx_gpu_backend_errors_when_no_gpu_provider_is_available(self):
        ort = SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
        with patch.dict("sys.modules", {"onnxruntime": ort}):
            for device in ("cuda:0", "maca:0"):
                with self.subTest(device=device), self.assertRaisesRegex(RuntimeError, "unavailable"):
                    create_backend({"backend": "onnx", "device": device})

    def test_onnx_gpu_backend_uses_requested_provider_and_rejects_fallback(self):
        ort = Mock()
        ort.get_available_providers.return_value = [
            "CPUExecutionProvider", "MACAExecutionProvider", "CUDAExecutionProvider"
        ]
        session = ort.InferenceSession.return_value
        session.get_providers.return_value = ["MACAExecutionProvider"]
        with patch.dict("sys.modules", {"onnxruntime": ort}):
            runtime = create_backend({"backend": "onnx", "device": "maca:2"})
            self.assertIs(runtime.load_session("graph.onnx"), session)
            ort.InferenceSession.assert_called_once_with(
                "graph.onnx", sess_options=ort.SessionOptions.return_value,
                providers=[("MACAExecutionProvider", {"device_id": 2})],
            )
            ort.SessionOptions.return_value.add_session_config_entry.assert_called_once_with(
                "session.disable_cpu_ep_fallback", "1"
            )
            session.disable_fallback.assert_called_once_with()
            session.get_providers.return_value = ["CPUExecutionProvider"]
            with self.assertRaisesRegex(RuntimeError, "Requested MACAExecutionProvider"):
                runtime.load_session("graph.onnx")


if __name__ == "__main__":
    unittest.main()
