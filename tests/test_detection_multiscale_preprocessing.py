import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from src.lineages.detection.components.preprocessors import build_preprocessor


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "registry" / "detection"
LEGACY = json.loads((ROOT / "tests" / "fixtures" / "multiscale_legacy_preprocess.json").read_text())


def records():
    return [json.loads(path.read_text()) for path in REGISTRY.rglob("model.json")
            if json.loads(path.read_text()).get("lineage") == "multiscale_detection"]


class GraphModel:
    def __init__(self):
        self.canvas = (640, 960)
        self.dtype = np.float32
        self.input_name = "images"
        self.stride = 32


class TorchModel:
    def __init__(self):
        self.stride = 32
        self.fp16 = False
        self.device = "cpu"


class MultiscalePreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = records()
        cls.by_loader = {}
        for record in cls.records:
            cls.by_loader.setdefault(record["components"]["loader"], []).append(record)

    def _model(self, record):
        return GraphModel() if record["components"]["loader"] == "onnx_yolo" else TorchModel()

    def _images(self, same_shapes=False):
        shapes = [(377, 991), (991, 377)] if not same_shapes else [(377, 991), (377, 991)]
        return [Image.fromarray(np.random.default_rng(7 + i).integers(
            0, 256, (h, w, 3), dtype=np.uint8)) for i, (h, w) in enumerate(shapes)]

    def test_all_32_records_use_one_configured_preprocessor(self):
        self.assertEqual(len(self.records), 32)
        for record in self.records:
            self.assertEqual(record["components"]["preprocessor"], "configured")
            preprocess = record["preprocess"]
            self.assertEqual(set(preprocess), {"canvas", "image_steps", "batch_steps", "geometry"})
            self.assertTrue(preprocess["image_steps"])
            self.assertTrue(preprocess["batch_steps"])

    def test_four_legacy_routes_build_from_declared_operations(self):
        expected = {"ultralytics", "yolov5", "nemotron", "onnx_yolo"}
        self.assertTrue(expected.issubset(self.by_loader))
        for loader in sorted(expected):
            record = self.by_loader[loader][0]
            prepare = build_preprocessor(record["preprocess"], self._model(record), "cpu")
            images = self._images()[:1] if loader == "nemotron" else self._images()
            inputs, geometry = prepare(images)
            if loader == "onnx_yolo":
                self.assertIsInstance(inputs, dict)
                pixels = next(iter(inputs.values()))
                self.assertEqual(pixels.shape, (2, 3, 640, 960))
                self.assertEqual(pixels.dtype, np.float32)
            else:
                self.assertIsInstance(inputs, torch.Tensor)
                self.assertEqual(tuple(inputs.shape[:2]), (len(images), 3))
                self.assertEqual(inputs.dtype, torch.float32)
            if loader == "nemotron":
                self.assertEqual(geometry[0], (377, 991))
                self.assertEqual(geometry[1], (1024, 1024))
            else:
                self.assertEqual(len(geometry), 2)
                self.assertEqual(geometry[0][0], (377, 991))
                self.assertEqual(geometry[1][0], (991, 377))

    def test_batch_order_and_equal_shape_auto_stride(self):
        record = next(r for r in self.records
                      if r["components"]["loader"] == "ultralytics"
                      and any(s["type"] == "image_letterbox" and
                              s.get("kwargs", {}).get("auto_same_shapes")
                              for s in r["preprocess"]["image_steps"]))
        prepare = build_preprocessor(record["preprocess"], self._model(record), "cpu")
        inputs, geometry = prepare(self._images(same_shapes=True))
        self.assertEqual(tuple(inputs.shape[0:2]), (2, 3))
        self.assertEqual([g[0] for g in geometry], [(377, 991), (377, 991)])


    def test_legacy_and_configured_preprocessing_match(self):
        from src.lineages.detection.components.configured_yolo import bind_image_operations, prepare_images
        from src.lineages.detection.components.nemotron_boxes import bind_canvas_images, prepare as prepare_nemotron
        from src.lineages.detection.components.onnx_yolo import YoloGraph, bind_graph_images, prepare as prepare_graph
        yolov5_source = ROOT / "src/lineages/detection/components/yolov5_rect.py"

        cases = [
            ("yolo_pixels", "registry/detection/Ultralytics/YOLOv8/model.json"),
            ("yolov5_rect", "registry/detection/keremberke/yolov5m-license-plate/model.json"),
            ("fit_canvas", "registry/detection/nvidia/nemotron-graphic-elements-v1/model.json"),
            ("graph_letterbox", "registry/detection/unity/inference-engine-yolo/model.json"),
        ]
        for legacy_kind, current_path in cases:
            old = LEGACY[legacy_kind]
            record = json.loads((ROOT / current_path).read_text())
            model = self._model(record)
            images = self._images() if legacy_kind in ("yolo_pixels", "yolov5_rect") else self._images()[:1]
            if legacy_kind == "yolo_pixels":
                old_model = TorchModel()
                legacy_prepare = lambda imgs: prepare_images(imgs, old_model, old["preprocess"],
                                                                  bind_image_operations(old["preprocess"]))
            elif legacy_kind == "yolov5_rect":
                old_model = TorchModel()
                module_path = yolov5_source
                parsed = ast.parse(module_path.read_text())
                selected = [node for node in parsed.body if isinstance(node, ast.FunctionDef)
                            and node.name in {"bind_rect_images", "prepare_batch"}]
                namespace = {"bind_slots": __import__(
                    "src.lineages.detection.components.registry", fromlist=["bind_slots"]).bind_slots,
                    "rect_batch_hw": __import__(
                    "src.lineages.detection.components.preprocessors", fromlist=["rect_batch_hw"]).rect_batch_hw,
                    "resize_hw": __import__(
                    "src.lineages.detection.components.preprocessors", fromlist=["resize_hw"]).resize_hw,
                    "resize": __import__(
                    "src.lineages.detection.components.preprocessors", fromlist=["resize"]).resize,
                    "letterbox": __import__(
                    "src.lineages.detection.components.preprocessors", fromlist=["letterbox"]).letterbox,
                    "layout": __import__(
                    "src.lineages.detection.components.preprocessors", fromlist=["layout"]).layout,
                    "stack": __import__(
                    "src.lineages.detection.components.preprocessors", fromlist=["stack"]).stack,
                    "rescale": __import__(
                    "src.lineages.detection.components.preprocessors", fromlist=["rescale"]).rescale,
                    "torch": torch, "np": np}
                exec(compile(ast.Module(body=selected, type_ignores=[]), str(module_path), "exec"), namespace)
                legacy_prepare = lambda imgs: namespace["prepare_batch"](
                    imgs, old_model, old["preprocess"],
                    namespace["bind_rect_images"](old["preprocess"]))
            elif legacy_kind == "fit_canvas":
                legacy_prepare = lambda imgs: prepare_nemotron(imgs, config=old["preprocess"],
                    operations=bind_canvas_images(old["preprocess"]), device="cpu")
            else:
                old_model = GraphModel()
                graph = YoloGraph(None, old_model.input_name, old_model.canvas, old_model.dtype)
                legacy_prepare = lambda imgs: prepare_graph(imgs, graph=graph,
                    operations=bind_graph_images(old["preprocess"]))
            old_values, old_geometry = legacy_prepare(images)
            new_values, new_geometry = build_preprocessor(record["preprocess"], model, "cpu")(images)
            if legacy_kind == "graph_letterbox":
                old_array = old_values["images"]
                new_array = new_values["images"]
                np.testing.assert_array_equal(new_array, old_array)
            else:
                torch.testing.assert_close(new_values, old_values, rtol=0, atol=0)
            self.assertEqual(new_geometry, old_geometry, legacy_kind)

    def test_config_only_resize_and_rescale_changes(self):
        record = self.by_loader["ultralytics"][0]
        images = self._images()
        baseline, _ = build_preprocessor(record["preprocess"], self._model(record), "cpu")(images)
        changed = copy.deepcopy(record["preprocess"])
        resize = next(step for step in changed["image_steps"] if step["type"] == "image_resize_to_side")
        resize["kwargs"]["size"] = 320
        resized, _ = build_preprocessor(changed, self._model(record), "cpu")(images)
        self.assertEqual(tuple(baseline.shape), tuple(resized.shape))
        self.assertFalse(torch.equal(baseline, resized))

        changed = copy.deepcopy(record["preprocess"])
        rescale = next(step for step in changed["batch_steps"] if step["type"] == "rescale_batch")
        rescale["kwargs"]["divisor"] = 127.5
        scaled, _ = build_preprocessor(changed, self._model(record), "cpu")(images)
        torch.testing.assert_close(scaled, baseline * 2)

    def test_normalize_component_and_valid_order_change_need_no_pipeline_change(self):
        record = self.by_loader["nemotron"][0]
        images = self._images()
        original = copy.deepcopy(record["preprocess"])
        original_pixels, _ = build_preprocessor(original, self._model(record), "cpu")(images[:1])
        normalized = copy.deepcopy(original)
        normalized["image_steps"].append({"type": "image_normalize", "kwargs": {
            "mean": [0, 0, 0], "std": [2, 2, 2], "axis": 0}})
        normalized_pixels, _ = build_preprocessor(normalized, self._model(record), "cpu")(images[:1])
        torch.testing.assert_close(normalized_pixels, original_pixels / 2)

        reordered = copy.deepcopy(original)
        ops = reordered["image_steps"]
        clip = next(i for i, step in enumerate(ops) if step["type"] == "image_clip")
        rescale = next(i for i, step in enumerate(ops) if step["type"] == "image_rescale_if_max")
        ops[clip]["kwargs"] = {"maximum": 1}
        ops[clip], ops[rescale] = ops[rescale], ops[clip]
        reordered_pixels, _ = build_preprocessor(reordered, self._model(record), "cpu")(images[:1])
        self.assertFalse(torch.equal(original_pixels, reordered_pixels))


if __name__ == "__main__":
    unittest.main()
