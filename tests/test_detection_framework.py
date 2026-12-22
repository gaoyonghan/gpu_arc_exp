import json
import unittest
from importlib import import_module
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.lineages.detection.components.postprocessors import build_postprocessor
from src.lineages.detection.components.preprocessors import _resize_chw
from src.lineages.detection.components.loaders import build_loader
from src.registry import LINEAGES, build_lineage, load_model_record


PROJECT = Path(__file__).resolve().parents[1]


class DetectionFrameworkTests(unittest.TestCase):
    def setUp(self):
        self.models = [
            "facebook/detr-resnet-50",
            "Ultralytics/YOLOv8",
            "omlab/VLM-FO1-3B-v01",
            "allenai/WildDet3D",
        ]

    @staticmethod
    def decoder(record):
        module, name = LINEAGES[record['lineage']]
        lineage = getattr(import_module(module), name)
        return build_postprocessor(record['components']['postprocess'], lineage.outputs)

    def test_registered_recipes_bind_without_loading_weights(self):
        records = json.loads((PROJECT / 'registry/model_registry.json').read_text())
        models = [key for key, value in records.items() if value['task'] == 'detection']
        self.assertTrue(set(self.models).issubset(models))
        for model_id in models:
            with self.subTest(model_id=model_id):
                record = load_model_record(model_id, PROJECT)
                self.assertEqual(record["task"], "detection")
                self.assertTrue(record["lineage"])
                with patch('src.lineages.detection.pipeline.build_loader') as loader:
                    spec = record['components']
                    self.assertTrue(callable(build_loader(spec['network'], spec['checkpoint'])))
                    lineage = build_lineage(record, 'weights', None)
                    loader.return_value.assert_called_once_with('weights', None)
                    self.assertTrue(all(callable(f) for f in (lineage.preprocess, lineage.predict, lineage.postprocess)))

    def test_query_set_postprocess_preserves_query_box_pairing(self):
        record = load_model_record(self.models[0], PROJECT)
        postprocess = self.decoder(record)
        prepared = SimpleNamespace(geometry=[{"original_hw": [100, 200], "scale": [1.0, 1.0]}])
        raw = {
            "logits": np.array([[[4.0, 0.0, -4.0], [0.0, 3.0, -4.0]]]),
            "pred_boxes": np.array([[[0.5, 0.5, 0.2, 0.4], [0.25, 0.25, 0.1, 0.1]]]),
        }
        bundle = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(id2label={0: "a", 1: "b"})))
        result = postprocess(raw, prepared, {}, bundle)
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]), 2)
        self.assertEqual(result[0][0]["bbox_xyxy"], [80.0, 30.0, 120.0, 70.0])
        self.assertEqual(result[0][0]["category_id"], 0)
        self.assertEqual(result[0][1]["candidate_index"], 1)

    def test_dense_postprocess_threshold_nms_and_unletterbox(self):
        record = load_model_record(self.models[1], PROJECT)
        postprocess = self.decoder(record)
        prepared = SimpleNamespace(geometry=[{
            "original_hw": [100, 100], "scale": [6.4, 6.4],
            "padding_ltrb": [0, 0, 0, 0],
        }])
        # [B, 4 + classes, N], with two overlapping candidates.
        raw = np.array([[[320, 322], [320, 320], [100, 100], [100, 100], [0.9, 0.8], [0.0, 0.0]]], dtype=np.float32)
        bundle = SimpleNamespace(model=SimpleNamespace(names=["a", "b"]))
        result = postprocess((raw, None), prepared, {}, bundle)
        self.assertEqual(len(result[0]), 1)
        self.assertEqual(result[0][0]["category_id"], 0)
        self.assertEqual(result[0][0]["bbox_xyxy"], [42.1875, 42.1875, 57.8125, 57.8125])

    def test_3d_formatter_retains_2d_and_3d_boxes(self):
        record = load_model_record(self.models[3], PROJECT)
        postprocess = self.decoder(record)
        prepared = SimpleNamespace(geometry=[{"original_hw": [10, 20], "scale": [2, 2],
                                               "padding_ltrb": [3, 5, 3, 5]}])
        raw = SimpleNamespace(boxes=[np.array([[5, 9, 19, 23]])], boxes3d=[np.zeros((1, 12))],
                              scores=[np.array([.75])], scores_2d=[np.array([.8])],
                              scores_3d=[np.array([.6])], class_ids=[np.array([2])])
        result = postprocess(raw, prepared, {"texts": ["a", "b", "c"]}, SimpleNamespace(model=None))
        self.assertEqual(result[0][0]["bbox_xyxy"], [1.0, 2.0, 8.0, 9.0])
        self.assertEqual(len(result[0][0]["bbox_3d"]), 12)
        self.assertEqual(result[0][0]["category_id"], 2)

    def test_resize_chw_numpy_fallback_matches_torch(self):
        torch = import_module("torch")
        F = import_module("torch.nn.functional")
        rng = np.random.default_rng(2718)
        for source_hw, target_hw in (((7, 11), (5, 8)), ((5, 8), (9, 3)), ((1, 4), (3, 7))):
            with self.subTest(source_hw=source_hw, target_hw=target_hw):
                pixels = rng.random((3, *source_hw), dtype=np.float32)
                expected = F.interpolate(torch.from_numpy(pixels)[None], size=target_hw,
                                         mode="bilinear", align_corners=False, antialias=False)[0].numpy()
                state = {"pixels": [pixels.copy()], "geometry": [{}]}

                def without_torch_functional(name):
                    if name == "torch.nn.functional":
                        raise ImportError(name)
                    return import_module(name)

                with patch("src.lineages.detection.components.preprocessors.import_module",
                           side_effect=without_torch_functional):
                    _resize_chw(state, *target_hw)
                np.testing.assert_allclose(state["pixels"][0], expected, rtol=1e-6, atol=1e-6)
                self.assertEqual(state["geometry"][0]["input_hw"], target_hw)

    def test_resize_chw_antialias_requires_torch(self):
        state = {"pixels": [np.zeros((3, 8, 8), dtype=np.float32)], "geometry": [{}]}
        with patch("src.lineages.detection.components.preprocessors.import_module",
                   side_effect=ImportError("torch unavailable")):
            with self.assertRaisesRegex(RuntimeError, "antialias=True requires"):
                _resize_chw(state, 4, 4, antialias=True)

    def test_detection_model_configs_are_valid_json(self):
        for model_id in self.models:
            with self.subTest(model_id=model_id):
                record = load_model_record(model_id, PROJECT)
                self.assertIn(record["lineage"], {
                    "query_set_detection", "dense_prediction",
                    "sequence_grounding", "three_d_detection",
                })


if __name__ == "__main__":
    unittest.main()
