"""Component interfaces for the direct semantic-mask inference flow."""

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    processor: Any


class ModelLoader(Protocol):
    def load(self, model_path, options, runtime) -> ModelBundle: ...


class Preprocessor(Protocol):
    def preprocess(self, images, model_bundle: ModelBundle): ...


class Predictor(Protocol):
    def predict(self, model_bundle: ModelBundle, inputs): ...


class Postprocessor(Protocol):
    def postprocess(self, model_output, target_sizes): ...
