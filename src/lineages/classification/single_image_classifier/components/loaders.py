from dataclasses import dataclass
from pathlib import Path

from ..contracts import ModelLoader


@dataclass
class HuggingFaceModelBundle:
    processor: object
    model: object


class HuggingFaceLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(model_path, local_files_only=True, **options)
        model = runtime.prepare_model(model)
        model.eval()
        return HuggingFaceModelBundle(processor=processor, model=model)


class UltralyticsLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        if len(runtime.devices) > 1:
            raise ValueError("Ultralytics classification currently supports one device")

        weight_path = Path(model_path)
        if not weight_path.is_file():
            raise FileNotFoundError(f"Ultralytics checkpoint not found: {weight_path}")

        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("The ultralytics package is required for this model lineage") from error

        return YOLO(str(weight_path))
