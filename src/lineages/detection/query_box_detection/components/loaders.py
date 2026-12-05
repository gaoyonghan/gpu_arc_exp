def load_hf_detector(model_path, options, backend):
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForObjectDetection

    processor = AutoImageProcessor.from_pretrained(
        model_path, local_files_only=True, **options.get("processor", {"use_fast": False})
    )
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if hasattr(config, "use_pretrained_backbone"):
        config.use_pretrained_backbone = False
    factory = AutoModelForObjectDetection
    if options.get("model_type") == "detr_segmentation":
        from transformers import DetrForSegmentation
        factory = DetrForSegmentation
    model = factory.from_pretrained(model_path, config=config, local_files_only=True)
    return processor, backend.prepare_model(model.eval())
