import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.registry import build_lineage, load_model_record


class InvalidConfigTest(unittest.TestCase):
    def test_bad_loader_cannot_open_weights(self):
        root = Path(__file__).resolve().parents[1]
        for model in ('facebook/detr-resnet-101', 'IDEA-Research/grounding-dino-tiny'):
            record = load_model_record(model, root)
            record['network']['type'] = 'misspelled_loader'
            record['request'] = {'categories': ['example']}
            with patch('src.lineages.detection.prompt_conditioned_detection.pipeline.load_pretrained_local'):
                with self.subTest(model=model), self.assertRaisesRegex((ValueError, KeyError), 'misspelled_loader'):
                    build_lineage(record, '/nonexistent/weights', SimpleNamespace(device='cpu'))

    def test_duplicate_nested_recipe_keys_rejected_at_registry_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / 'registry'
            registry.mkdir()
            (registry / 'models.json').write_text(json.dumps({'demo': {'model_config': 'recipe.json', 'task': 'detection'}}))
            (registry / 'recipe.json').write_text('{"components":{"loader":"first","loader":"second"}}')
            with self.assertRaisesRegex(ValueError, 'Duplicate JSON key.*loader'):
                load_model_record('demo', tmp)

    def test_unknown_fields_and_competing_checkpoint_records_are_rejected(self):
        for recipe, message in (
            ({'preproccess': {}}, 'preproccess'),
            ({'checkpoint': {}, 'weights': {}}, 'either weights or checkpoint'),
        ):
            with self.subTest(recipe=recipe), tempfile.TemporaryDirectory() as tmp:
                registry = Path(tmp) / 'registry'
                registry.mkdir()
                (registry / 'models.json').write_text(json.dumps({
                    'demo': {'model_config': 'recipe.json', 'task': 'detection'},
                }))
                (registry / 'recipe.json').write_text(json.dumps(recipe))
                with self.assertRaisesRegex(ValueError, message):
                    load_model_record('demo', tmp)
