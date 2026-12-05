import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from src.lineages.classification.shared_encoder_multi_head import pipeline
from src.lineages.classification.shared_encoder_multi_head.components.predictors import PooledFeaturePredictor
from src.lineages.classification.shared_encoder_multi_head.components.postprocessors import PerHeadTopKPostprocessor


class MultiHeadTests(unittest.TestCase):
    def test_four_heads_share_one_encoding_and_rank_independently(self):
        names = ("material", "shape", "colour", "size")
        heads = {name: nn.Linear(2, 2, bias=False) for name in names}
        for i, head in enumerate(heads.values()):
            head.weight.data.copy_(torch.eye(2) * (1 if i % 2 == 0 else -1))
        encoder = nn.Identity()
        calls = Mock(return_value=None)
        encoder.register_forward_hook(calls)
        network = pipeline.SharedEncoderNetwork(encoder, heads, PooledFeaturePredictor())
        scores = network(torch.tensor([[3., 1.], [1., 3.]]))
        calls.assert_called_once()
        first, second = PerHeadTopKPostprocessor().postprocess(scores, 1)
        self.assertEqual([first[n][0]['class_id'] for n in names], [0, 1, 0, 1])
        self.assertEqual([second[n][0]['class_id'] for n in names], [1, 0, 1, 0])

    def test_model_record_selects_prediction_implementation(self):
        class AlternatePredictor:
            def encode(self, encoder, pixels):
                return encoder(pixels) * 2

            def predict_head(self, head, features):
                return -head(features)

        record = {"components": {"loader": "fixture", "preprocessor": "fixture",
                                 "predictor": "alternate", "postprocessor": "per_head_topk"}}
        runtime = Mock(prepare_model=nn.Identity(), move_batch=nn.Identity())
        with (patch.dict(pipeline.LOADERS, fixture=lambda path: (nn.Identity(), {"test": nn.Identity()})),
              patch.dict(pipeline.PREPROCESSORS, fixture=lambda path: nn.Identity()),
              patch.dict(pipeline.PREDICTORS, alternate=AlternatePredictor)):
            lineage = pipeline.SharedEncoderMultiHeadLineage.from_record(record, None, runtime)
        result = lineage.predict_batch(torch.tensor([[3., 1.]]), top_k=1)
        self.assertEqual(result, [{"test": [{"class_id": 1, "score": -2.0}]}])
