import json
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


@dataclass
class TimmModelBundle:
    model: object
    transform: object


class TimmLoader(ModelLoader):
    def load(self, model_path, options, runtime):
        import timm
        from timm.data import create_transform, resolve_data_config

        root = Path(model_path)
        config = json.loads((root / "config.json").read_text())
        model = timm.create_model(
            config["architecture"], pretrained=True, num_classes=config["num_classes"],
            pretrained_cfg=config["pretrained_cfg"],
            pretrained_cfg_overlay={"file": str(root / "model.safetensors")},
        )
        transform = create_transform(**resolve_data_config({}, model=model), is_training=False)
        return TimmModelBundle(runtime.prepare_model(model.eval()), transform)
