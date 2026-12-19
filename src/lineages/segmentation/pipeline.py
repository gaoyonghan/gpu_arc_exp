"""The lineage controls input geometry. All model choices come from the recipe."""

from pathlib import Path

from .components import loaders, postprocessors, predictors, preprocessors
from .contracts import Prediction, Sample


class SegmentationStages:
    strategy = None
    axes = "YX"

    def __init__(self, spec, model_path, backend):
        self.forward = spec["forward"]
        if self.strategy and self.forward["strategy"] != self.strategy:
            raise ValueError(f"{self.axes} requires {self.strategy} inference")
        self.backend = backend
        self.model = loaders.load_model(spec, Path(model_path), backend)
        self.preprocess = preprocessors.build_preprocessor(
            spec["preprocess"], Path(model_path), self.model, backend.device
        )
        self.postprocess = postprocessors.build_postprocessor(spec["postprocess"])

    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record["components"], model_path, backend)

    def context(self, sample):
        raise NotImplementedError

    def predict_batch(self, samples):
        contexts = [
            self.context(s if isinstance(s, Sample) else Sample(str(i), s))
            for i, s in enumerate(samples)
        ]
        for context in contexts:
            self.preprocess(context)
        results = []
        with self.backend.inference_context():
            for context, raw in predictors.predict(
                self.model, contexts, self.forward, self.backend
            ):
                mask = self.postprocess(raw, context)
                axes = context.extras.pop("axes", self.axes)
                if mask.ndim != len(axes) or (
                    self.axes != "YX" and mask.shape != context.size
                ):
                    raise ValueError(
                        f"{context.sample.sample_id}: invalid {axes} prediction shape {mask.shape}"
                    )
                results.append(Prediction(mask, axes, context.extras))
        return results
