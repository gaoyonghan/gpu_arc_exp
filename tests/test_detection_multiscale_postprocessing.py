"""Synthetic new/legacy multiscale decoder comparisons; not model accuracy tests."""
import ast
import copy
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path

import torch

from src.lineages.detection.components.postprocessors import build_postprocessor
from src.lineages.detection.components.registry import bind_slots

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'registry' / 'detection'
BASELINE = ROOT / 'tests' / 'fixtures' / 'multiscale_baseline'


def _load_legacy_modules():
    package_name = 'multiscale_legacy_baseline'
    package = types.ModuleType(package_name)
    package.__path__ = [str(BASELINE)]
    sys.modules[package_name] = package
    sys.modules[f'{package_name}.registry'] = importlib.import_module(
        'src.lineages.detection.components.registry'
    )
    sys.modules[f'{package_name}.postprocessors'] = importlib.import_module(
        'src.lineages.detection.components.postprocessors'
    )
    modules = {}
    for name in ('configured_yolo', 'nemotron_boxes'):
        spec = importlib.util.spec_from_file_location(f'{package_name}.{name}', BASELINE / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module

    source = (BASELINE / 'yolov5_rect.py').read_text()
    tree = ast.parse(source)
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in {'bind_rect_boxes', 'decode_image', 'decode_batch'}]
    module = types.ModuleType(f'{package_name}.yolov5_rect')
    module.__dict__.update({'bind_slots': bind_slots})
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(BASELINE / 'yolov5_rect.py'), 'exec'),
         module.__dict__)
    modules['yolov5_rect'] = module
    return modules


def _equal_result(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise AssertionError(f'length mismatch: {len(left)} != {len(right)}')
        for a, b in zip(left, right, strict=True):
            _equal_result(a, b)
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError(f'key mismatch: {left.keys()} != {right.keys()}')
        for key in left:
            _equal_result(left[key], right[key])
    else:
        if left != right:
            raise AssertionError(f'value mismatch: {left!r} != {right!r}')


class MultiscalePostprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.legacy = _load_legacy_modules()
        cls.records = []
        for path in sorted(REGISTRY.rglob('model.json')):
            record = json.loads(path.read_text())
            if record.get('lineage') == 'multiscale_detection':
                cls.records.append((path, record))

    def test_all_32_configurations_bind(self):
        self.assertEqual(len(self.records), 32)
        for path, record in self.records:
            with self.subTest(model=record['model_id'] if 'model_id' in record else str(path)):
                self.assertNotIn('postprocessor', record['components'])
                self.assertTrue(callable(build_postprocessor(
                    record['postprocess'], labels=record.get('network', {}).get('labels')
                )))

    def test_all_32_synthetic_outputs_match_legacy_decoders(self):
        for path, record in self.records:
            with self.subTest(model=str(path)):
                output, geometry, threshold = self._synthetic(record)
                new = build_postprocessor(record['postprocess'],
                                          labels=record.get('network', {}).get('labels'))
                actual = new(output, geometry, threshold)
                recipe = copy.deepcopy(record['postprocess'])
                contract = recipe['contract']
                recipe['operations'].pop('size_filter', None)
                recipe['operations'].pop('thresholds', None)
                if contract == 'ultralytics_rows':
                    recipe['operations'].pop('rank', None)
                    operations = self.legacy['configured_yolo'].bind_box_operations(recipe)
                    expected = self.legacy['configured_yolo'].decode_boxes(
                        output, geometry, threshold, recipe, operations
                    )
                elif contract == 'rectangular_rows':
                    module = self.legacy['yolov5_rect']
                    operations = module.bind_rect_boxes(recipe)
                    expected = module.decode_batch(output, geometry, threshold, recipe, operations)
                else:
                    module = self.legacy['nemotron_boxes']
                    operations = module.bind_yolox_boxes(recipe)
                    expected = module.decode(
                        output, geometry, threshold, recipe=recipe,
                        labels=record['network']['labels'], operations=operations
                    )
                _equal_result(expected, actual)

    def _synthetic(self, record):
        torch.manual_seed(127)
        recipe = record['postprocess']
        contract = recipe['contract']
        if contract == 'yolox_rows':
            labels = record['network']['labels']
            n, h, w = 9, 64, 96
            raw = torch.rand(n, 5 + len(labels))
            raw[:, :4] = torch.tensor([30., 30., 16., 14.])
            raw[:, 4:] = torch.linspace(.05, .95, n).unsqueeze(1)
            return raw, ((h, w), tuple(recipe['parameters'].get('size', (64, 96)))), .2
        if contract == 'rectangular_rows':
            n, classes, h, w = 12, 3, 72, 96
            raw = torch.rand(1, n, 5 + classes)
            raw[:, :, :4] *= 40
            raw[:, :, 4:] = torch.linspace(.05, .95, n).view(1, n, 1)
            return (raw,), [((h, w), 1., (0., 0.))], .2

        head = recipe['head']
        h, w, n = 72, 96, 12
        if head in ('end_to_end', 'one_to_one'):
            rows = torch.rand(1, n, 6)
            rows[..., :4] *= 40
            rows[..., 4] = torch.linspace(.05, .95, n)
            rows[..., 5] = torch.arange(n) % 3
            output = rows
        elif head == 'mask_scores':
            proto_count, classes = 4, 3
            rows = torch.rand(1, 4 + classes + proto_count, n)
            rows[:, :4] *= 40
            rows[:, 4:4 + classes] = torch.linspace(.05, .95, n)
            proto = torch.rand(1, proto_count, 16, 16)
            output = ((rows, proto), None)
        elif head == 'objectness':
            classes = 3
            rows = torch.rand(1, n, 5 + classes)
            rows[:, :, :4] *= 40
            rows[:, :, 4:] = torch.linspace(.05, .95, n).view(1, n, 1)
            output = rows
        else:
            classes = 3
            rows = torch.rand(1, 4 + classes, n)
            rows[:, :4] *= 40
            rows[:, 4:] = torch.linspace(.05, .95, n)
            output = rows
        geometry = [((h, w), 1., (0., 0.))]
        return output, geometry, .2


if __name__ == '__main__':
    unittest.main()
