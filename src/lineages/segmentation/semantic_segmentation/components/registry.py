from ..contracts import ModelLoader
from .loaders import HuggingFaceLoader
from .postprocessors import SemanticMaskPostprocessor
from .predictors import HuggingFacePredictor
from .preprocessors import HuggingFacePreprocessor

LOADERS: dict[str, type[ModelLoader]] = {
    "huggingface_loader": HuggingFaceLoader,
    "huggingface": HuggingFaceLoader,
}
COMPONENTS = {
    "loader": LOADERS,
    "preprocessor": {
        "huggingface_preprocessor": HuggingFacePreprocessor,
        "huggingface": HuggingFacePreprocessor,
    },
    "predictor": {
        "huggingface_predictor": HuggingFacePredictor,
        "huggingface_logits": HuggingFacePredictor,
    },
    "postprocessor": {
        "semantic_mask_postprocessor": SemanticMaskPostprocessor,
        "semantic_mask": SemanticMaskPostprocessor,
    },
}


def build_components(record):
    return {
        role: choices[record["components"][role]]()
        for role, choices in COMPONENTS.items()
    }
