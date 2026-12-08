from .loaders import build_transformers_config, build_weighted_network, prepare_module


def load_hf_model(model_path, record, backend):
    loader = record['components']['loader']
    if loader not in ('configured_hf_queries', 'detr_encoder_decoder'):
        raise ValueError(f"Unsupported query loader: {loader!r}")
    from transformers import AutoModelForObjectDetection, DetrForSegmentation

    config = build_transformers_config(record['network'])
    if hasattr(config, "use_pretrained_backbone"):
        config.use_pretrained_backbone = False
    factory = AutoModelForObjectDetection
    if loader == 'detr_encoder_decoder':
        from .detr_network import QueryDetector
        factory = QueryDetector
    elif record.get('options', {}).get("model_type") == "detr_segmentation":
        factory = DetrForSegmentation
    model = build_weighted_network(factory, config, model_path, record['weights'])
    return prepare_module(model, backend)
