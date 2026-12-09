from torch import nn

from ..components.loaders import build_module
from ..components.postprocessors import build_postprocessor
from ..components.predictors import forward
from ..pipeline import ClassificationStages, build_batch_preprocessor, load_model


class SharedEncoder(nn.Module):
    def __init__(self, encoder, heads, feature_field):
        super().__init__()
        self.encoder = encoder
        self.heads = nn.ModuleDict(heads)
        self.field = feature_field

    def forward(self, pixels):
        encoded = self.encoder(pixels)
        features = encoded[self.field] if self.field else encoded
        return {name: head(features) for name, head in self.heads.items()}


class SharedEncoderMultiHeadLineage(ClassificationStages):
    @staticmethod
    def build_network(network, state, directory):
        encoder = build_module(network["encoder"], state)
        heads = {
            name: build_module(spec, state) for name, spec in network["heads"].items()
        }
        return SharedEncoder(encoder, heads, network.get("feature_field"))

    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record["components"]
        model = load_model(spec, model_path, runtime, cls.build_network)
        return cls(
            model=model,
            preprocess=build_batch_preprocessor(spec, runtime),
            predict=cls.bind_forward(forward, runtime, spec["forward"]),
            postprocess=build_postprocessor(spec["postprocess"]),
        )

    def predict_batch(self, images, top_k):
        inputs = self.preprocess(images)
        output = self.predict(self.model, inputs)
        return self.postprocess(output, top_k)
