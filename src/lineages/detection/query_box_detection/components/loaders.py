from transformers import AutoConfig, AutoImageProcessor, AutoModelForObjectDetection


def load_hf_detector(model_path, options, backend):
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True, **options)
    model = AutoModelForObjectDetection.from_pretrained(model_path, config=config, local_files_only=True)
    return processor, backend.prepare_model(model.eval())
