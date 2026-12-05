import json
from pathlib import Path

import torch
from torch import nn

from .contracts import Encoder, Fusion, Head, Postprocessor, Preprocessor
from .components.registry import CHECKPOINT_READERS, ENCODERS, FUSIONS, HEADS, POSTPROCESSORS, PREPROCESSORS


class DualBranchNetwork(nn.Module):
    def __init__(self, left_encoder: Encoder, right_encoder: Encoder, fusion: Fusion, head: Head):
        super().__init__()
        self.left_encoder = left_encoder
        self.right_encoder = right_encoder
        self.fusion = fusion
        self.head = head

    def forward(self, left_pixels, right_pixels):
        left_features = self.left_encoder(left_pixels)
        right_features = self.right_encoder(right_pixels)
        combined = self.fusion(left_features, right_features)
        return self.head(combined)


class DualBranchFeatureFusionLineage:
    def __init__(self, network, left_preprocessor: Preprocessor, right_preprocessor: Preprocessor,
                 postprocess: Postprocessor, runtime, dtype):
        self.network = network
        self.left_preprocessor = left_preprocessor
        self.right_preprocessor = right_preprocessor
        self.postprocess = postprocess
        self.runtime = runtime
        self.dtype = dtype

    @classmethod
    def from_record(cls, record, model_path, runtime):
        path = Path(model_path)
        config = json.loads((path / 'config.json').read_text())
        parts = record['components']
        reader = CHECKPOINT_READERS[record['checkpoint_reader']]
        groups = reader(path / record['checkpoint'])

        def load_branch(branch):
            encoder = ENCODERS[branch['encoder']](path, config, groups[branch['weights_prefix']])
            preprocessor = PREPROCESSORS[branch['preprocessor']](path, config)
            return encoder, preprocessor

        left, preprocess_left = load_branch(parts['left'])
        right, preprocess_right = load_branch(parts['right'])
        head = HEADS[parts['head']](config, groups[parts['head_weights_prefix']])
        network = DualBranchNetwork(left, right, FUSIONS[parts['fusion']], head)
        dtype = getattr(torch, record['autocast_dtype']) if 'autocast_dtype' in record else None
        return cls(runtime.prepare_model(network.eval()), preprocess_left, preprocess_right,
                   POSTPROCESSORS[parts['postprocessor']], runtime, dtype)

    def predict_batch(self, images, top_k):
        left_pixels = self.runtime.move_batch(self.left_preprocessor(images))
        right_pixels = self.runtime.move_batch(self.right_preprocessor(images))
        with torch.autocast(self.runtime.device.type, dtype=self.dtype, enabled=self.dtype is not None):
            scores = self.network(left_pixels, right_pixels)
        return self.postprocess(scores, top_k)
