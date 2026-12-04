from importlib import import_module


COMPONENTS = {
    "timm_loader": (
        "src.lineages.classification.single_image_classifier.components.loaders",
        "TimmLoader",
    ),
    "timm_preprocessor": (
        "src.lineages.classification.single_image_classifier.components.preprocessors",
        "TimmPreprocessor",
    ),
    "timm_predictor": (
        "src.lineages.classification.single_image_classifier.components.predictors",
        "TimmPredictor",
    ),
    "huggingface_loader": (
        "src.lineages.classification.single_image_classifier.components.loaders",
        "HuggingFaceLoader",
    ),
    "huggingface_preprocessor": (
        "src.lineages.classification.single_image_classifier.components.preprocessors",
        "HuggingFacePreprocessor",
    ),
    "grayscale_normalize_preprocessor": (
        "src.lineages.classification.single_image_classifier.components.preprocessors",
        "GrayscaleNormalizePreprocessor",
    ),
    "huggingface_predictor": (
        "src.lineages.classification.single_image_classifier.components.predictors",
        "HuggingFacePredictor",
    ),
    "ultralytics_loader": (
        "src.lineages.classification.single_image_classifier.components.loaders",
        "UltralyticsLoader",
    ),
    "ultralytics_predictor": (
        "src.lineages.classification.single_image_classifier.components.predictors",
        "UltralyticsPredictor",
    ),
    "identity_preprocessor": (
        "src.lineages.classification.single_image_classifier.components.preprocessors",
        "IdentityPreprocessor",
    ),
    "topk_postprocessor": (
        "src.lineages.classification.single_image_classifier.components.postprocessors",
        "TopKPostprocessor",
    ),
    "ultralytics_probs_topk_postprocessor": (
        "src.lineages.classification.single_image_classifier.components.postprocessors",
        "UltralyticsProbsTopKPostprocessor",
    ),
}


def build_component(name):
    try:
        module_name, class_name = COMPONENTS[name]
    except KeyError as error:
        raise KeyError(f"Unknown single-image classifier component: {name}") from error
    component_type = getattr(import_module(module_name), class_name)
    return component_type()


def build_components(model_record):
    names = model_record["components"]
    return {
        "loader": build_component(names["loader"]),
        "preprocessor": build_component(names["preprocessor"]),
        "predictor": build_component(names["predictor"]),
        "postprocessor": build_component(names["postprocessor"]),
    }
