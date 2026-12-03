from dataclasses import dataclass

from src.lineages.classification.single_image_classifier.contracts import ModelLoader, Predictor, Preprocessor
from transformers import AutoImageProcessor, AutoModelForImageClassification

@dataclass
class HuggingFaceModelBundle:
    processor: object
    model: object


class HuggingFaceLoader(ModelLoader):
    def load(self, model_path, options, runtime):

        processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(model_path, local_files_only=True, **options)
        model = runtime.prepare_model(model)
        model.eval()
        return HuggingFaceModelBundle(processor=processor, model=model)


class HuggingFacePreprocessor(Preprocessor):
    def preprocess(self, images, model_bundle):
        return model_bundle.processor(images=images, return_tensors="pt")


class HuggingFacePredictor(Predictor):
    def predict(self, model_bundle, inputs, runtime):
        return model_bundle.model(**inputs).logits
