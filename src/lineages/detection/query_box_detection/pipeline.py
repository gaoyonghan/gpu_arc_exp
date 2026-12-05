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


@dataclass
class QueryBoxDetectionLineage:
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
        return cls(processor, model, backend, PREPROCESSORS[parts["preprocessor"]],
                   PREDICTORS[parts["predictor"]], POSTPROCESSORS[parts["postprocessor"]])

    def predict_batch(self, images, threshold):
        original_sizes = [(image.height, image.width) for image in images]
        inputs = self.backend.move_batch(self.preprocess(self.processor, images))
        outputs = self.predict(self.model, inputs)
        return self.postprocess(self.processor, outputs, original_sizes, threshold)
