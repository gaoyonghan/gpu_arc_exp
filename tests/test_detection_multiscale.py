"""The production multiscale bindings must preserve native geometry and batching."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from src.registry import build_lineage, load_model_record
from src.lineages.detection.multiscale_detection import pipeline

ROOT = Path(__file__).resolve().parents[1]
BACKEND = SimpleNamespace(device=torch.device('cpu'))


class MultiscaleContract(unittest.TestCase):
    def test_unknown_stages_fail_with_component_name(self):
        for stage in ('loader', 'preprocessor', 'predictor', 'postprocessor'):
            with self.subTest(stage=stage):
                record = load_model_record('Ultralytics/YOLOv8', ROOT)
                if stage == 'predictor':
                    record['forward']['type'] = 'missing_step'
                elif stage == 'postprocessor':
                    record['postprocess']['contract'] = 'missing_step'
                else:
                    record['components'][stage] = 'missing_step'
                # Avoid loading an actual weight when exercising a later-stage lookup.
                expected_error = ValueError if stage == 'postprocessor' else KeyError
                with self.assertRaisesRegex(expected_error, 'missing_step'):
                    if stage == 'loader':
                        build_lineage(record, ROOT, BACKEND)
                    else:
                        with patch.object(pipeline, 'load_runtime', return_value=(object(), None)):
                            build_lineage(record, ROOT, BACKEND)

    def test_batch_policy_controls_forward_call_count_and_order(self):
        record = load_model_record('Ultralytics/YOLO26', ROOT)
        images = [Image.new('RGB', (32, 32), (v, 0, 0)) for v in (18, 30)]
        for policy, expected in [('single', [1, 1]), ('native', [2])]:
            record['batch_policy'] = policy
            seen = []

            class Native:
                stride, fp16, device = 32, False, 'cpu'

                def __call__(self, tensor, *, augment):
                    seen.append(len(tensor))
                    output = torch.tensor([[[100., 100., 200., 200., 0., 0.]]]).repeat(len(tensor), 1, 1)
                    output[:, 0, 4] = tensor[:, 0, 0, 0]
                    return output

            with patch.object(pipeline, 'load_runtime', return_value=(Native(), None)):
                lineage = build_lineage(record, ROOT, BACKEND)
                rows = lineage.predict_batch(images, .05)
            self.assertEqual(seen, expected)
            torch.testing.assert_close(torch.tensor([r[0]['score'] for r in rows]), torch.tensor([18, 30])/255)

    def test_rounding_policy_restores_original_box_y(self):
        # Odd total pad: an unrounded inverse removes 16.5 pixels, versus 16 for a rounded inverse.
        image = Image.new('RGB', (64, 31))
        record = load_model_record('Ultralytics/YOLO26', ROOT)
        record['preprocess']['canvas']['kwargs']['size'] = 64
        record['preprocess']['image_steps'][1]['kwargs']['auto_same_shapes'] = False
        record['preprocess']['geometry']['kwargs']['round_inverse_pad'] = False
        class FixedOutput:
            stride, fp16, device = 32, False, 'cpu'
            def __call__(self, tensor, *, augment):
                return torch.tensor([[[2., 20., 12., 30., .9, 0.]]])
        with patch.object(pipeline, 'load_runtime', return_value=(FixedOutput(), None)):
            for rounded, expected_y in [(False, 3.5), (True, 4.)]:
                record['preprocess']['geometry']['kwargs']['round_inverse_pad'] = rounded
                lineage = build_lineage(record, ROOT, BACKEND)
                row, = lineage.predict_batch([image], .1)[0]
                self.assertEqual(row['bbox_xyxy'], [2., expected_y, 12., expected_y+10])

    def test_rectangular_order_is_the_baseline_aspect_ratio_order(self):
        record = load_model_record('Ultralytics/YOLOv8', ROOT)
        with patch.object(pipeline, 'load_runtime', return_value=(object(), None)):
            lineage = build_lineage(record, ROOT, BACKEND)
        inputs = SimpleNamespace(load=lambda row: Image.new('RGB', row['size']))
        rows = [dict(file_name='z',size=(20,40)),dict(file_name='b',size=(60,30)),dict(file_name='a',size=(40,20))]
        self.assertEqual([r['file_name'] for r in lineage.order_inputs(rows, inputs)], ['a', 'b', 'z'])
