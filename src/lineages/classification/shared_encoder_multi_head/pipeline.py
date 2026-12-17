from torch import nn

from ..components.loaders import build_module
from ..components.postprocessors import build_postprocessor
from ..components.predictors import forward
from ..pipeline import ClassificationStages, build_batch_preprocessor, load_model


class SharedEncoder(nn.Module):
    def __init__(self, encoder, heads, feature_field, token_index=None):
        super().__init__()
        self.encoder = encoder
        self.heads = nn.ModuleDict(heads)
        self.field = feature_field
        self.token_index = token_index

    def forward(self, pixels):
        encoded = self.encoder(pixels)
        features = encoded[self.field] if self.field else encoded
        if self.token_index is not None:
            features = features[:, self.token_index]
        return {name: head(features) for name, head in self.heads.items()}


class SharedEncoderMultiHeadLineage(ClassificationStages):
    @staticmethod
    def build_network(network, state, directory):
        encoder = build_module(network['encoder'], state, directory)
        if 'feature_module' in network:
            encoder = encoder.get_submodule(network['feature_module'])
        heads = {name: build_module(spec, state, directory) for name, spec in network['heads'].items()}
        return SharedEncoder(encoder, heads, network.get('feature_field'), network.get('token_index'))

    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record['components']
        model = load_model(spec, model_path, runtime, cls.build_network)
        return cls(
            model=model,
            preprocess=build_batch_preprocessor(spec, runtime),
            predict=cls.bind_forward(forward, runtime, spec['forward']),
            postprocess=build_postprocessor(spec['postprocess']),
        )

    def predict_batch(self, images, top_k):
        inputs = self.preprocess(images)
        output = self.predict(self.model, inputs)
        return self.postprocess(output, top_k)
