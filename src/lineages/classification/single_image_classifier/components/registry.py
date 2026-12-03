from importlib import import_module


COMPONENTS = {
    "huggingface_loader": (
        "src.lineages.classification.single_image_classifier.components.huggingface",
        "HuggingFaceLoader",
    ),
    "huggingface_preprocessor": (
        "src.lineages.classification.single_image_classifier.components.huggingface",
        "HuggingFacePreprocessor",
    ),
    "huggingface_predictor": (
        "src.lineages.classification.single_image_classifier.components.huggingface",
        "HuggingFacePredictor",
    ),
    "ultralytics_loader": (
        "src.lineages.classification.single_image_classifier.components.ultralytics",
        "UltralyticsLoader",
    ),
    "ultralytics_predictor": (
        "src.lineages.classification.single_image_classifier.components.ultralytics",
        "UltralyticsPredictor",
    ),
    "identity_preprocessor": (
        "src.lineages.classification.single_image_classifier.components.common",
        "IdentityPreprocessor",
    ),
    "topk_postprocessor": (
        "src.lineages.classification.single_image_classifier.components.common",
        "TopKPostprocessor",
    ),
    "ultralytics_probs_topk_postprocessor": (
        "src.lineages.classification.single_image_classifier.components.ultralytics",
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
