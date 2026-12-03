from dataclasses import dataclass
from pathlib import Path

from src.lineages.classification.single_image_classifier.contracts import ModelLoader, Predictor, InputProcessor


@dataclass
class HuggingFaceModelBundle:
    processor: object
    model: object


class HuggingFaceLoader(ModelLoader):
    def load(self, model_record, runtime):
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        options = model_record.get("options", {})
        model_source = model_record.get("model_path") or model_record["model_id"]
        cache_dir = model_record.get("cache_dir")
        local_options = {"local_files_only": options.get("local_files_only", True)}
        if cache_dir and not Path(model_source).is_dir():
            local_options["cache_dir"] = cache_dir

        processor = AutoImageProcessor.from_pretrained(model_source, **local_options)
        model_options = dict(local_options)
        if "use_safetensors" in options:
            model_options["use_safetensors"] = options["use_safetensors"]
        model = AutoModelForImageClassification.from_pretrained(model_source, **model_options)
        model = runtime.prepare_model(model)
        model.eval()
        return HuggingFaceModelBundle(processor=processor, model=model)


class HuggingFaceProcessor(InputProcessor):
    def process(self, images, model_bundle):
        return model_bundle.processor(images=images, return_tensors="pt")


class HuggingFacePredictor(Predictor):
    def predict(self, model_bundle, inputs, runtime):
        return model_bundle.model(**inputs).logits
