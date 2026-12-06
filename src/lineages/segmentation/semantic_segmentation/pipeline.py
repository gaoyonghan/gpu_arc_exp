from .components.registry import build_components
from .contracts import ModelBundle, Postprocessor, Predictor, Preprocessor


class SemanticSegmentationLineage:
    def __init__(self, model_bundle: ModelBundle, components, runtime):
        self.model_bundle = model_bundle
        self.preprocessor: Preprocessor = components["preprocessor"]
        self.predictor: Predictor = components["predictor"]
        self.postprocessor: Postprocessor = components["postprocessor"]
        self.runtime = runtime

    @classmethod
    def from_record(cls, model_record, model_path, runtime):
        components = build_components(model_record)
        bundle = components["loader"].load(
            model_path, model_record.get("options", {}), runtime
        )
        return cls(bundle, components, runtime)

    def predict_batch(self, images):
        images = list(images)
        inputs = self.preprocessor.preprocess(images, self.model_bundle)
        inputs = self.runtime.move_batch(inputs)
        logits = self.predictor.predict(self.model_bundle, inputs)
        sizes = [(image.height, image.width) for image in images]
        return self.postprocessor.postprocess(logits, sizes)
