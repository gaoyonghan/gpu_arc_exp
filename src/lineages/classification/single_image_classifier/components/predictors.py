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


class TimmPredictor(Predictor):
    def predict(self, model_bundle, inputs, runtime):
        return model_bundle.model(inputs)
