from transformers import AutoConfig, AutoModelForObjectDetection, DetrForSegmentation

from ...components.loaders import load_pretrained_local, prepare_module


def load_hf_model(model_path, options, backend):
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if hasattr(config, "use_pretrained_backbone"):
        config.use_pretrained_backbone = False
    factory = AutoModelForObjectDetection
    if options.get("model_type") == "detr_segmentation":
        factory = DetrForSegmentation
    model = load_pretrained_local(factory, model_path, config=config)
    return prepare_module(model, backend)
