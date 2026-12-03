from importlib import import_module


COMPONENTS = {
    "huggingface_loader": (
        "src.lineages.classification.single_image_classifier.components.huggingface",
        "HuggingFaceLoader",
    ),
    "huggingface_processor": (
        "src.lineages.classification.single_image_classifier.components.huggingface",
        "HuggingFaceProcessor",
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
    "identity_processor": (
        "src.lineages.classification.single_image_classifier.components.common",
        "IdentityProcessor",
    ),
    "softmax_topk_decoder": (
        "src.lineages.classification.single_image_classifier.components.common",
        "SoftmaxTopKDecoder",
    ),
    "ultralytics_probs_topk_decoder": (
        "src.lineages.classification.single_image_classifier.components.ultralytics",
        "UltralyticsProbsTopKDecoder",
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
        "processor": build_component(names["processor"]),
        "predictor": build_component(names["predictor"]),
        "decoder": build_component(names["decoder"]),
    }
