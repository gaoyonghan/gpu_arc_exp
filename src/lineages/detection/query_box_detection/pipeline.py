from dataclasses import dataclass
from importlib import import_module


COMPONENT_SETS = {
    "configured_hf_queries": ("configured_boxes", "ConfiguredQueryBoxes"),
    "hf_detector": ("huggingface_boxes", "HuggingFaceBoxes"),
    "nemotron": ("nemotron_boxes", "NemotronBoxes"),
    "onnx_detr": ("onnx_boxes", "OnnxDetrBoxes"),
    "text_detector": ("text_detector", "TextBoxDetection"),
}


@dataclass
class QueryBoxDetectionLineage:
    components: object
    single_image: bool = False

    @classmethod
    def from_record(cls, record, model_path, backend):
        loader = record["components"]["loader"]
        module_name, class_name = COMPONENT_SETS[loader]
        module = import_module(f".components.{module_name}", __package__)
        components = getattr(module, class_name).from_record(record, model_path, backend)
        return cls(components, single_image=loader in ("nemotron", "onnx_detr"))

    def predict_batch(self, images, threshold):
        # The pinned ONNX graph and the Nemotron wrapper take one image per call.
        batches = ([image] for image in images) if self.single_image else (images,)
        predictions = []
        for batch in batches:
            inputs, context = self.components.prepare(batch)
            outputs = self.components.forward(inputs)
            predictions.extend(self.components.decode(outputs, context, threshold))
        return predictions
