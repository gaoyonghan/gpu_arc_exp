class HuggingFacePredictor:
    def predict(self, model_bundle, inputs):
        return model_bundle.model(**inputs).logits
