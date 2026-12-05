from importlib import import_module


COMPONENTS = {
    "bombek_loader": (
        "src.lineages.classification.direct_score_classification.components.bombek",
        "BombekLoader",
    ),
    "clip_attribute_loader": (
        "src.lineages.classification.direct_score_classification.components.clip_attributes",
        "ClipAttributeLoader",
    ),
    "ensemble_pixels": (
        "src.lineages.classification.direct_score_classification.components.preprocessors",
        "EnsemblePixels",
    ),
    "ensemble_logits": (
        "src.lineages.classification.direct_score_classification.components.predictors",
        "EnsembleLogitsPredictor",
    ),
    "attribute_scores": (
        "src.lineages.classification.direct_score_classification.components.predictors",
        "AttributeScoresPredictor",
    ),
    "binary_probability": (
        "src.lineages.classification.direct_score_classification.components.postprocessors",
        "BinaryProbabilityPostprocessor",
    ),
    "per_head_topk": (
        "src.lineages.classification.direct_score_classification.components.postprocessors",
        "PerHeadTopKPostprocessor",
    ),
    "bicubic_imagenet_crop": (
        "src.lineages.classification.direct_score_classification.components.preprocessors",
        "BicubicImageNetCrop",
    ),
    "vit_hybrid_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "VitHybridLoader",
    ),
    "explicit_processor_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "ExplicitProcessorLoader",
    ),
    "legacy_timm_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "LegacyTimmLoader",
    ),
    "cifar_resnet_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "CifarResNetLoader",
    ),
    "mambavision_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "MambaVisionLoader",
    ),
    "sumsub_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "SumsubLoader",
    ),
    "vit_h5_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "VitH5Loader",
    ),
    "grayscale_image_processor": (
        "src.lineages.classification.direct_score_classification.components.preprocessors",
        "GrayscaleImageProcessor",
    ),
    "imagenet_resnet_preprocessor": (
        "src.lineages.classification.direct_score_classification.components.preprocessors",
        "ImageNetResNetPreprocessor",
    ),
    "keras_center_crop_preprocessor": (
        "src.lineages.classification.direct_score_classification.components.preprocessors",
        "KerasCenterCropPreprocessor",
    ),
    "mapping_logits_predictor": (
        "src.lineages.classification.direct_score_classification.components.predictors",
        "MappingLogitsPredictor",
    ),
    "reversed_binary_topk": (
        "src.lineages.classification.direct_score_classification.components.postprocessors",
        "ReversedBinaryTopK",
    ),

    "enot_checkpoint_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "EnotCheckpointLoader",
    ),
    "model_transform_preprocessor": (
        "src.lineages.classification.direct_score_classification.components.preprocessors",
        "ModelTransformPreprocessor",
    ),
    "tensor_predictor": (
        "src.lineages.classification.direct_score_classification.components.predictors",
        "TensorPredictor",
    ),
    "resize_center_crop_preprocessor": (
        "src.lineages.classification.direct_score_classification.components.preprocessors",
        "ResizeCenterCropPreprocessor",
    ),
    "timm_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "TimmLoader",
    ),
    "timm_preprocessor": (
        "src.lineages.classification.direct_score_classification.components.preprocessors",
        "ModelTransformPreprocessor",
    ),
    "timm_predictor": (
        "src.lineages.classification.direct_score_classification.components.predictors",
        "TensorPredictor",
    ),
    "spider_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "SpiderLoader",
    ),
    "huggingface_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "HuggingFaceLoader",
    ),
    "huggingface_preprocessor": (
        "src.lineages.classification.direct_score_classification.components.preprocessors",
        "HuggingFacePreprocessor",
    ),
    "grayscale_normalize_preprocessor": (
        "src.lineages.classification.direct_score_classification.components.preprocessors",
        "GrayscaleNormalizePreprocessor",
    ),
    "huggingface_predictor": (
        "src.lineages.classification.direct_score_classification.components.predictors",
        "HuggingFacePredictor",
    ),
    "ultralytics_loader": (
        "src.lineages.classification.direct_score_classification.components.loaders",
        "UltralyticsLoader",
    ),
    "ultralytics_predictor": (
        "src.lineages.classification.direct_score_classification.components.predictors",
        "UltralyticsPredictor",
    ),
    "identity_preprocessor": (
        "src.lineages.classification.direct_score_classification.components.preprocessors",
        "IdentityPreprocessor",
    ),
    "topk_postprocessor": (
        "src.lineages.classification.direct_score_classification.components.postprocessors",
        "TopKPostprocessor",
    ),
    "ultralytics_probs_topk_postprocessor": (
        "src.lineages.classification.direct_score_classification.components.postprocessors",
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
