"""ImageNet zero-shot classification using MobileCLIP-S0's paired text model."""

from ..components.apple_models import build_mobileclip_zero_shot
from ..components.postprocessors import build_mobileclip_postprocessor
from ..components.predictors import forward
from ..components.preprocessors import build_transform_preprocessor
from ..pipeline import ClassificationStages


class MobileCLIPZeroShotLineage(ClassificationStages):
    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record["components"]
        model, transform, classifier = build_mobileclip_zero_shot(spec, model_path, runtime)
        return cls(
            model=model,
            preprocess=build_transform_preprocessor(transform, runtime),
            predict=cls.bind_forward(forward, runtime, {}),
            postprocess=build_mobileclip_postprocessor(classifier),
        )

    def predict_batch(self, images, top_k):
        inputs = self.preprocess(images)
        output = self.predict(self.model, inputs)
        return self.postprocess(output, top_k)
