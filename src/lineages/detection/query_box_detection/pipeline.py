from functools import partial
from importlib import import_module
from dataclasses import dataclass
from collections.abc import Callable

from .components.loaders import load_hf_detector
from .components.postprocessors import decode_query_boxes
from .components.predictors import predict_queries
from .components.preprocessors import prepare_pixels


LOADERS = {"hf_detector": load_hf_detector}
PREPROCESSORS = {"hf_pixels": prepare_pixels}
PREDICTORS = {"hf_queries": predict_queries}
POSTPROCESSORS = {"hf_query_boxes": decode_query_boxes}


COMPONENT_SETS = {
    "nemotron": ("nemotron_boxes.pipeline", "NemotronBoxes"),
    "onnx_detr": ("onnx_boxes.pipeline", "OnnxDetrBoxes"),
    "text_detector": ("text_boxes.pipeline", "TextBoxDetection"),
}


@dataclass
class QueryBoxDetectionLineage:
    components: object
    single_image: bool = False

    @classmethod
    def from_record(cls, record, model_path, backend):
        name = record['components']['loader']
        if name in COMPONENT_SETS:
            module, factory = COMPONENT_SETS[name]
            impl = getattr(import_module('src.lineages.detection.' + module), factory)
            components = impl.from_record(record, model_path, backend)
            return cls(components, single_image=name in ('nemotron', 'onnx_detr'))
        return cls(HuggingFaceBoxes.from_record(record, model_path, backend))

    def predict_batch(self, images, threshold):
        # The pinned ONNX graph and the Nemotron wrapper take one image per call.
        batches = ([image] for image in images) if self.single_image else (images,)
        predictions = []
        for batch in batches:
            inputs, context = self.components.prepare(batch)
            outputs = self.components.forward(inputs)
            predictions.extend(self.components.decode(outputs, context, threshold))
        return predictions


@dataclass
class HuggingFaceBoxes:
    processor: object
    model: object
    backend: object
    preprocess: Callable
    predict: Callable
    postprocess: Callable

    @classmethod
    def from_record(cls, record, model_path, backend):
        parts = record["components"]
        processor, model = LOADERS[parts["loader"]](model_path, record.get("options", {}), backend)
        options = record.get("options", {})
        preprocess = partial(PREPROCESSORS[parts["preprocessor"]], **options.get("prepare", {}))
        return cls(processor, model, backend, preprocess, PREDICTORS[parts["predictor"]],
                   partial(POSTPROCESSORS[parts["postprocessor"]], **options.get("decode", {})))

    def prepare(self, images):
        original_sizes = [(image.height, image.width) for image in images]
        inputs = self.backend.move_batch(self.preprocess(self.processor, images))
        return inputs, original_sizes

    def forward(self, inputs):
        return self.predict(self.model, inputs)

    def decode(self, outputs, original_sizes, threshold):
        return self.postprocess(self.processor, outputs, original_sizes, threshold)
