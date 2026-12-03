from src.lineages.classification.single_image_classifier.components.registry import build_components


class SingleImageClassifierLineage:
    """Fixed single-image classification flow assembled from registered components."""

    def __init__(self, model_bundle, components, runtime):
        self.model_bundle = model_bundle
        self.preprocessor = components["preprocessor"]
        self.predictor = components["predictor"]
        self.postprocessor = components["postprocessor"]
        self.runtime = runtime

    @classmethod
    def from_record(cls, model_record, model_path, runtime):
        components = build_components(model_record)
        model_bundle = components["loader"].load(model_path, model_record.get("options", {}), runtime)
        return cls(model_bundle, components, runtime)

    def predict_batch(self, images, top_k):
        inputs = self.preprocessor.preprocess(images, self.model_bundle)
        inputs = self.preprocessor.move_inputs(inputs, self.runtime)
        model_output = self.predictor.predict(self.model_bundle, inputs, self.runtime)
        return self.postprocessor.postprocess(model_output, top_k)
