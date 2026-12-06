class HuggingFacePreprocessor:
    def preprocess(self, images, model_bundle):
        return model_bundle.processor(images=images, return_tensors="pt")
