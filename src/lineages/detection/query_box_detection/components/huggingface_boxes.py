from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from .loaders import load_hf_detector
from .postprocessors import decode_query_boxes
from .predictors import predict_queries
from .preprocessors import prepare_pixels


LOADERS = {"hf_detector": load_hf_detector}
PREPROCESSORS = {"hf_pixels": prepare_pixels}
PREDICTORS = {"hf_queries": predict_queries}
POSTPROCESSORS = {"hf_query_boxes": decode_query_boxes}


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
        options = record.get("options", {})
        processor, model = LOADERS[parts["loader"]](model_path, options, backend)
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
