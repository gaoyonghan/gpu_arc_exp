from transformers import AutoConfig, AutoModelForObjectDetection
from ...components.loaders import load_pretrained_local, prepare_module
from transformers import AutoImageProcessor
from transformers import AutoImageProcessor


def load_hf_detector(model_path, options, backend):

    processor = AutoImageProcessor.from_pretrained(
        model_path, local_files_only=True, **options.get("processor", {"use_fast": False})
    )
    return processor, load_hf_model(model_path, options, backend)


def load_hf_model(model_path, options, backend):

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if hasattr(config, "use_pretrained_backbone"):
        config.use_pretrained_backbone = False
    factory = AutoModelForObjectDetection
    if options.get("model_type") == "detr_segmentation":
        factory = DetrForSegmentation
    model = load_pretrained_local(factory, model_path, config=config)
    return prepare_module(model, backend)
