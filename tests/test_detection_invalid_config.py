import json
from pathlib import Path
import tempfile
import unittest

from src.registry import build_lineage, load_model_record


class InvalidConfigTest(unittest.TestCase):
    def test_bad_loader_cannot_open_weights(self):
        root = Path(__file__).resolve().parents[1]
        for model in ('facebook/detr-resnet-101', 'IDEA-Research/grounding-dino-tiny'):
            record = load_model_record(model, root)
            record['components']['loader'] = 'misspelled_loader'
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, 'misspelled_loader'):
                build_lineage(record, '/nonexistent/weights', None)

    def test_duplicate_nested_recipe_keys_rejected_at_registry_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / 'registry'
            registry.mkdir()
            (registry / 'models.json').write_text(json.dumps({'demo': {'model_config': 'recipe.json', 'task': 'detection'}}))
            (registry / 'recipe.json').write_text('{"components":{"loader":"first","loader":"second"}}')
            with self.assertRaisesRegex(ValueError, 'Duplicate JSON key.*loader'):
                load_model_record('demo', tmp)
