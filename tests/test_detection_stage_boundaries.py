"""Exercise the data passed between stages, without loading model weights."""
import json
from pathlib import Path
import unittest
import numpy as np
from src.lineages.detection.components.registry import resolve


class StageBoundaries(unittest.TestCase):
    def test_fractional_letterbox_inverse(self):
        import torch

        letterbox = resolve('preprocess', 'letterbox')
        undo = resolve('postprocess', 'undo_letterbox')
        image = np.zeros((31, 47, 3), dtype=np.uint8)
        padded, geom = letterbox(image, (64, 64))
        self.assertEqual(padded.shape[:2], geom.canvas_hw)
        # Exercise an odd total pad as well as a non-square source.
        _, geom = letterbox(image, (65, 64))
        gains, offsets = geom.ratio_pad
        self.assertNotEqual(offsets[1], geom.pad_ltrb[1])
        original = torch.tensor([[2., 4., 23., 28.]])
        encoded = original * gains[0] + torch.tensor(offsets * 2)
        torch.testing.assert_close(undo(encoded, gains[0], offsets), original)

    def test_onnx_scores_and_coordinates_match_first_version(self):
        from src.lineages.detection.query_box_detection.components.onnx_boxes import OnnxDetrBoxes
        config = Path(__file__).resolve().parents[1] / 'registry/detection/Xenova/detr-resnet-50/model.json'
        detector = OnnxDetrBoxes(json.loads(config.read_text()), session=None)
        # The background winner must be removed after softmax, not before it.
        logits = np.array([[[1, 1, 5], [2, -2, 0], [0, 2, -2]]], dtype=np.float32)
        boxes = np.array([[[.5, .5, .5, .25], [.5, .5, 1, 1], [.25, .25, .5, .5]]], dtype=np.float32)
        rows, = detector.decode([boxes, logits], (41, 73), .1)
        self.assertEqual([row['class_id'] for row in rows], [0, 1])
        np.testing.assert_allclose([row['bbox_xyxy'] for row in rows], [[0, 0, 73, 41], [0, 0, 36.5, 20.5]])
        expected_score = 1 / (1 + np.exp(-2) + np.exp(-4))
        np.testing.assert_allclose([row['score'] for row in rows], expected_score, rtol=1e-6)
