"""Construct the selected upstream model from its public checkpoint."""

from dataclasses import replace
from importlib import import_module

import torch

from src.config import ROOT, read_json


def load_weights(model, checkpoint, device):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.to(device).eval()


def da3(recipe, model_path, backend):
    model = (
        import_module("depth_anything_3.api")
        .DepthAnything3.from_pretrained(str(model_path))
        .to(backend.device)
        .eval()
    )
    return model


def depth_anything_v1(recipe, model_path, backend):
    model = import_module("depth_anything.dpt").DepthAnything(
        read_json(model_path / "config.json")
    )
    return load_weights(model, model_path / recipe["checkpoint"], backend.device)


def depth_anything_v2(recipe, model_path, backend):
    model = import_module("depth_anything_v2.dpt").DepthAnythingV2(**recipe["network"])
    return load_weights(model, model_path / recipe["checkpoint"], backend.device)


def depth_pro(recipe, model_path, backend):
    config = replace(
        import_module("depth_pro.depth_pro").DEFAULT_MONODEPTH_CONFIG_DICT,
        checkpoint_uri=str(model_path / recipe["checkpoint"]),
    )
    model, _ = import_module("depth_pro").create_model_and_transforms(
        config=config, device=backend.device
    )
    model.eval()
    return model


def depthcrafter(recipe, model_path, backend):
    unet = import_module(
        "depthcrafter.unet"
    ).DiffusersUNetSpatioTemporalConditionModelDepthCrafter.from_pretrained(
        model_path, torch_dtype=torch.float16
    )
    model = (
        import_module("depthcrafter.depth_crafter_ppl")
        .DepthCrafterPipeline.from_pretrained(
            ROOT / recipe["base_model"],
            unet=unet,
            torch_dtype=torch.float16,
            variant="fp16",
        )
        .to(backend.device)
    )
    return model


def hf_depth(recipe, model_path, backend):
    model = (
        import_module("transformers")
        .AutoModelForDepthEstimation.from_pretrained(model_path, local_files_only=True)
        .to(backend.device)
        .eval()
    )
    return model


def lotus(recipe, model_path, backend):
    model = (
        import_module("pipeline")
        .LotusGPipeline.from_pretrained(model_path, torch_dtype=torch.float16)
        .to(backend.device)
    )
    return model


def marigold(recipe, model_path, backend):
    model = (
        import_module("diffusers")
        .MarigoldDepthPipeline.from_pretrained(
            model_path, torch_dtype=torch.float32, local_files_only=True
        )
        .to(backend.device)
    )
    model.set_progress_bar_config(disable=True)
    return model


LOADERS = {
    "da3": da3,
    "depth_anything_v1": depth_anything_v1,
    "depth_anything_v2": depth_anything_v2,
    "depth_pro": depth_pro,
    "depthcrafter": depthcrafter,
    "hf_depth": hf_depth,
    "lotus": lotus,
    "marigold": marigold,
}


def load_model(recipe, model_path, backend):
    return LOADERS[recipe["type"]](recipe, model_path, backend)
