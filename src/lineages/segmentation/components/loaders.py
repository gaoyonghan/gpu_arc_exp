"""Load the network and local checkpoint specified by a model recipe."""

from pathlib import Path


def hf_semantic_segmentation(model_path, checkpoint, config):
    return hf_segmentation(
        model_path, checkpoint, config, "AutoModelForSemanticSegmentation"
    )


def hf_segmentation(model_path, checkpoint, config, model_class):
    import transformers

    config = transformers.AutoConfig.for_model(**config)
    use_safetensors = {"torch": False, "safetensors": True}[checkpoint["type"]]
    # Transformers applies the parameter renames needed by older SegFormer weights.
    model, loading_info = getattr(transformers, model_class).from_pretrained(
        model_path / checkpoint["file"],
        config=config,
        use_safetensors=use_safetensors,
        local_files_only=True,
        output_loading_info=True,
    )
    _check_checkpoint(config.model_type, loading_info)
    return model


NETWORKS = {
    "hf_semantic_segmentation": hf_semantic_segmentation,
    "hf_segmentation": hf_segmentation,
}


def _check_checkpoint(model_type, info):
    missing = set(info.get("missing_keys", ()))
    unexpected = set(info.get("unexpected_keys", ()))
    if model_type == "dpt":
        # The first fusion block has no residual input to this unused branch.
        missing = {
            name
            for name in missing
            if not name.startswith("neck.fusion_stage.layers.0.residual_layer1.")
        }
    if model_type in {"mask2former", "maskformer", "oneformer"}:
        # Swin exports stage-specific features here. These final layernorms
        # and the older non-trainable position-index buffers are unused.
        missing = {
            name
            for name in missing
            if not name.endswith((".swin.layernorm.weight", ".swin.layernorm.bias"))
        }
        unexpected = {
            name for name in unexpected if not name.endswith(".relative_position_index")
        }
    if missing or unexpected or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError(
            f"Checkpoint differs from the recipe network: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}, mismatched={info.get('mismatched_keys')}"
        )


def load_model(spec, model_path, runtime):
    network = spec["network"]
    model = NETWORKS[network["type"]](
        Path(model_path), spec["checkpoint"], **network.get("kwargs", {})
    )
    return runtime.prepare_model(model.eval())
