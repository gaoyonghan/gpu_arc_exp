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

    def test_all_32_preprocessors_bind_and_run_on_cpu(self):
        for record in self.records:
            with self.subTest(loader=record["components"]["loader"], preprocess=record["preprocess"]):
                images = self._images()[:1] if record["batch_policy"] == "single" else self._images()
                inputs, geometry = build_preprocessor(record["preprocess"], self._model(record), "cpu")(images)
                values = next(iter(inputs.values())) if isinstance(inputs, dict) else inputs
                self.assertEqual(values.shape[0], len(images))
                if isinstance(values, torch.Tensor):
                    self.assertEqual(values.device.type, "cpu")
                    self.assertEqual(values.dtype, torch.float32)
                else:
                    self.assertEqual(values.dtype, np.float32)

    def test_runtime_device_and_dtype_are_forwarded(self):
        record = next(r for r in self.by_loader["ultralytics"]
                      if any(s["type"] == "rescale_batch" for s in r["preprocess"]["batch_steps"]))
        model = TorchModel()
        model.fp16 = True
        values, _ = build_preprocessor(record["preprocess"], model, torch.device("cpu"))(self._images()[:1])
        self.assertEqual(values.device.type, "cpu")
        self.assertEqual(values.dtype, torch.float16)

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
        import importlib.util
        def baseline(name):
            path = ROOT / "tests" / "fixtures" / "multiscale_baseline" / (name + ".py")
            module_name = "src.lineages.detection.components._baseline_" + name
            spec = importlib.util.spec_from_file_location(module_name, path)
            module = importlib.util.module_from_spec(spec)
            import sys
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            return module
        old_yolo = baseline("configured_yolo")
        old_nemotron = baseline("nemotron_boxes")
        old_onnx = baseline("onnx_yolo")
        bind_image_operations, prepare_images = old_yolo.bind_image_operations, old_yolo.prepare_images
        bind_canvas_images, prepare_nemotron = old_nemotron.bind_canvas_images, old_nemotron.prepare
        YoloGraph, bind_graph_images, prepare_graph = old_onnx.YoloGraph, old_onnx.bind_graph_images, old_onnx.prepare
        yolov5_source = ROOT / "tests/fixtures/multiscale_baseline/yolov5_rect.py"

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

    def test_all_32_against_baseline_pixel_values(self):
        import importlib.util
        import sys
        from unittest.mock import patch
        legacy = json.loads((ROOT / "tests/fixtures/multiscale_legacy_all_preprocess.json").read_text())
        modules = {}
        for name in ("configured_yolo", "nemotron_boxes", "onnx_yolo"):
            module_name = "src.lineages.detection.components._test_baseline_" + name
            spec = importlib.util.spec_from_file_location(module_name, ROOT / "tests/fixtures/multiscale_baseline" / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            modules[name] = module
        # The legacy YOLOv5 file imports its loader, unused in these pixel tests.
        source = ROOT / "tests/fixtures/multiscale_baseline/yolov5_rect.py"
        tree = ast.parse(source.read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"bind_rect_images", "prepare_batch"}]
        from src.lineages.detection.components import preprocessors as pre
        from src.lineages.detection.components.registry import bind_slots
        namespace = {**vars(pre), "bind_slots": bind_slots, "np": np, "torch": torch}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
        for path_string, cfg in legacy.items():
            record = json.loads((ROOT / path_string).read_text())
            kind = record["components"]["loader"]
            model = self._model(record)
            for images in (self._images()[:1], self._images(), self._images(same_shapes=True)):
                if kind in ("nemotron", "onnx_yolo"):
                    images = images[:1]
                with self.subTest(model=path_string, shapes=[im.size for im in images]):
                    actual, actual_geo = build_preprocessor(record["preprocess"], model, "cpu")(images)
                    if kind == "nemotron":
                        old = modules["nemotron_boxes"]
                        expected, old_geo = old.prepare(images, config=cfg, operations=old.bind_canvas_images(cfg), device="cpu")
                    elif kind == "onnx_yolo":
                        old = modules["onnx_yolo"]
                        graph = old.YoloGraph(None, model.input_name, model.canvas, model.dtype)
                        expected, old_geo = old.prepare(images, graph=graph, operations=old.bind_graph_images(cfg))
                    elif record["postprocess"]["contract"] == "rectangular_rows":
                        expected, old_geo = namespace["prepare_batch"](images, model, cfg, namespace["bind_rect_images"](cfg))
                    else:
                        old = modules["configured_yolo"]
                        expected, old_geo = old.prepare_images(images, model, cfg, old.bind_image_operations(cfg))
                    if isinstance(actual, dict):
                        np.testing.assert_array_equal(actual["images"], expected["images"])
                    else:
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertEqual(actual_geo, old_geo)

    def test_config_only_resize_and_rescale_changes(self):
        record = next(r for r in self.by_loader["ultralytics"]
                      if any(step["type"] == "image_resize_to_side"
                             for step in r["preprocess"]["image_steps"]))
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

class InverseGeometryRegression(unittest.TestCase):
    def test_canvas_inverse_uses_unrounded_original_dimensions(self):
        path = REGISTRY / 'AdamCodd' / 'YOLOv11n-face-detection' / 'model.json'
        record = json.loads(path.read_text())
        image = Image.new('RGB', (1000, 351))
        pixels, geometry = build_preprocessor(record['preprocess'], TorchModel(), 'cpu')([image])
        self.assertEqual(tuple(pixels.shape[-2:]), (256, 640))
        self.assertEqual(geometry, [((351, 1000), 0.64, (0, 16))])
