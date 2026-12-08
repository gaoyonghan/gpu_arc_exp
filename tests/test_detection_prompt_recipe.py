"""Exercise the prompt lineage's registered decoder against fixed model outputs."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from src.registry import build_lineage, load_model_record
from src.lineages.detection.prompt_conditioned_detection import pipeline

ROOT = Path(__file__).resolve().parents[1]


class PromptRecipeTest(unittest.TestCase):
    def detector(self, **changes):
        record = load_model_record('omlab/omdet-turbo-swin-tiny-hf', ROOT)
        record['request'] = {'categories': ['cat']}
        if 'box_format' in changes:
            record['postprocess']['operations']['convert']['kwargs']['source'] = changes.pop('box_format')
        record['postprocess'].update(changes)
        with patch.object(pipeline, 'load_pretrained_local'), patch.object(pipeline, 'load_configured_network'):
            return build_lineage(record, ROOT, SimpleNamespace(device=torch.device('cpu')))

    def test_score_and_box_settings_act_on_raw_fields_before_thresholding(self):
        raw = {'decoder_class_logits': torch.tensor([[[.25], [.75]]]),
               'decoder_coord_logits': torch.tensor([[[.1, .2, .5, .8], [.5, .5, .8, .9]]])}
        context = ([(100, 200)], None)
        original, = self.detector().decode(raw, context, .7)
        self.assertEqual(original, [])
        identity = [{'type': 'activate_scores', 'mode': 'identity'}]
        filtered, = self.detector(score_steps=identity).decode(raw, context, .7)
        self.assertEqual([r['score'] for r in filtered], [.75])
        torch.testing.assert_close(torch.tensor(filtered[0]['bbox_xyxy']), torch.tensor([20., 5., 180., 95.]))
        corners, = self.detector(score_steps=identity, box_format='xyxy').decode(raw, context, .7)
        torch.testing.assert_close(torch.tensor(corners[0]['bbox_xyxy']), torch.tensor([100., 50., 160., 90.]))

    def test_unknown_step_is_rejected(self):
        with self.assertRaisesRegex(KeyError, 'missing_op'):
            self.detector(score_steps=[{'type': 'missing_op'}])
