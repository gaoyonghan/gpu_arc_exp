import torch

from ..contracts import Predictor


class HuggingFacePredictor(Predictor):
    def predict(self, model_bundle, inputs, runtime):
        return model_bundle.model(**inputs).logits


class UltralyticsPredictor(Predictor):
    def predict(self, model_bundle, inputs, runtime):
        return model_bundle.predict(
            source=inputs,
            device=str(runtime.device),
            batch=len(inputs),
            verbose=False,
        )


class TensorPredictor(Predictor):
    def predict(self, model_bundle, inputs, runtime):
        return model_bundle.model(inputs)


class MappingLogitsPredictor(Predictor):
    def predict(self, model_bundle, inputs, runtime):
        return model_bundle.model(inputs)["logits"]


class AttributeScoresPredictor(Predictor):
    def predict(self, model_bundle, inputs, runtime):
        return model_bundle.model(**inputs)


class EnsembleLogitsPredictor(Predictor):
    def predict(self, model_bundle, inputs, runtime):
        with torch.autocast(runtime.device.type, dtype=torch.bfloat16, enabled=runtime.device.type == 'cuda'):
            logits, _, _ = model_bundle.model(**inputs)
        return logits
