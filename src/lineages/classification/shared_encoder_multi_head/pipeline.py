from torch import nn

from .components.loaders import load_clip_linear_heads
from .components.postprocessors import PerHeadTopKPostprocessor
from .components.predictors import PooledFeaturePredictor
from .components.preprocessors import ClipPixels


LOADERS = {"clip_linear_heads": load_clip_linear_heads}
PREPROCESSORS = {"clip_pixels": ClipPixels}
PREDICTORS = {"pooled_feature_heads": PooledFeaturePredictor}
POSTPROCESSORS = {"per_head_topk": PerHeadTopKPostprocessor}


class SharedEncoderNetwork(nn.Module):
    def __init__(self, encoder, heads, predictor):
        super().__init__()
        self.predictor = predictor
        self.encoder = encoder
        self.heads = nn.ModuleDict(heads)

    def forward(self, pixels):
        features = self.predictor.encode(self.encoder, pixels)
        return {
            name: self.predictor.predict_head(head, features)
            for name, head in self.heads.items()
        }


class SharedEncoderMultiHeadLineage:
    def __init__(self, preprocessor, network, postprocessor, runtime):
        self.preprocessor = preprocessor
        self.network = network
        self.postprocessor = postprocessor
        self.runtime = runtime

    @classmethod
    def from_record(cls, record, model_path, runtime):
        parts = record["components"]
        encoder, heads = LOADERS[parts["loader"]](model_path)
        predictor = PREDICTORS[parts["predictor"]]()
        network = SharedEncoderNetwork(encoder, heads, predictor)
        return cls(PREPROCESSORS[parts["preprocessor"]](model_path),
                   runtime.prepare_model(network.eval()), POSTPROCESSORS[parts["postprocessor"]](), runtime)

    def predict_batch(self, images, top_k):
        pixels = self.runtime.move_batch(self.preprocessor(images))
        scores_by_head = self.network(pixels)
        return self.postprocessor.postprocess(scores_by_head, top_k)
