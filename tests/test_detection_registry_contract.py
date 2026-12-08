"""A registration must select a unique recipe and executable operations."""
import inspect
import json
from pathlib import Path
import unittest

from src.registry import LINEAGES, load_model_record
from src.lineages.detection.components.registry import configured_steps, resolve


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'registry'


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f'duplicate JSON key: {key}')
        obj[key] = value
    return obj


class ModelRegistration(unittest.TestCase):
    def test_registered_recipes_are_distinct_and_reachable(self):
        records = json.loads((REGISTRY / 'models.json').read_text(), object_pairs_hook=unique_keys)
        recipes = [REGISTRY / row['model_config'] for row in records.values() if row['task'] == 'detection']
        self.assertEqual(len(recipes), len(set(recipes)), 'Multiple models share one recipe path')
        self.assertEqual(set(recipes), set((REGISTRY / 'detection').rglob('model.json')))
        for path in recipes:
            with self.subTest(path=path.relative_to(ROOT)):
                json.loads(path.read_text(), object_pairs_hook=unique_keys)

    def test_registered_steps_accept_recipe_parameters(self):
        records = json.loads((REGISTRY / 'models.json').read_text())
        for model, row in records.items():
            if row['task'] != 'detection':
                continue
            with self.subTest(model=model):
                recipe = load_model_record(model, ROOT)
                self.assertIn(recipe['lineage'], LINEAGES)
                pre = recipe['preprocess']
                if isinstance(pre, list):
                    for function in configured_steps('preprocess', pre):
                        inspect.signature(function).bind(object())
                for function in configured_steps('postprocess', recipe['postprocess'].get('score_steps', [])):
                    inspect.signature(function).bind(object())
                selector = recipe['postprocess'].get('select')
                if isinstance(selector, str):
                    resolve('postprocess', selector)
                weights = recipe.get('weights', {})
                if 'reader' in weights:
                    for field in ('reader', 'extract', 'bind'):
                        function, = configured_steps('loader', [weights[field]])
                        args = (object(), object()) if field == 'bind' else (object(),)
                        inspect.signature(function).bind(*args)
                    for function in configured_steps('loader', weights['transforms']):
                        inspect.signature(function).bind(object(), model=object())


class QueryGraphRecipeExecution(unittest.TestCase):
    """Use the production lineage to distinguish selecting a step from merely resolving it."""

    def test_graph_receives_configured_pixels_and_scores_follow_recipe_order(self):
        import numpy as np
        from PIL import Image
        from src.runtime.onnx_backend import OnnxBackend
        from unittest.mock import patch
        from src.registry import build_lineage

        captured = []

        class Graph:
            def run(self, names, inputs):
                captured.append(inputs)
                logits = np.array([[[1., 2., 4.]]], dtype=np.float32)
                boxes = np.array([[[.5, .5, .5, .5]]], dtype=np.float32)
                return [logits, boxes]

        record = load_model_record('Xenova/detr-resnet-50', ROOT)
        record['preprocess'][0] = dict(type='resize_image', shortest_edge=2, longest_edge=4,
                                       interpolation='bilinear')
        record['preprocess'][1]['factor'] = .5
        record['preprocess'][2].update(mean=[0, 0, 0], std=[1, 1, 1])
        image = Image.new('RGB', (8, 4), (20, 40, 60))
        with patch('src.lineages.detection.components.loaders.open_onnx_session', return_value=Graph()):
            def predict():
                lineage = build_lineage(record, ROOT, OnnxBackend({'device': 'cpu'}))
                rows, = lineage.predict_batch([image], .2)
                return rows

            self.assertEqual(predict(), [])  # Retain background in the softmax denominator.
            record['postprocess']['score_steps'].reverse()
            rows = predict()                # Remove background before calculating probabilities.
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['class_id'], 1)
            self.assertAlmostEqual(rows[0]['score'], 1 / (1 + np.exp(-1)), places=6)
            np.testing.assert_allclose(rows[0]['bbox_xyxy'], [2, 1, 6, 3])
            pixels = captured[-1]['pixel_values']
            self.assertEqual(pixels.shape, (1, 3, 2, 4))
            np.testing.assert_array_equal(pixels[0, :, 0, 0], [10., 20., 30.])
            mask = captured[-1]['pixel_mask']
            self.assertEqual(mask.shape, (1, 64, 64))
            self.assertEqual(mask.dtype, np.int64)
            self.assertTrue(np.all(mask == 1))
            record['postprocess']['score_steps'][0]['type'] = 'unregistered_operation'
            with self.assertRaisesRegex(KeyError, 'unregistered_operation'):
                predict()
            self.assertEqual(len(captured), 2)
