"""Construct depth networks from a model directory and the recipe's loader settings."""

from importlib import import_module


def load_hf_depth(path):
    from transformers import AutoModelForDepthEstimation

    return AutoModelForDepthEstimation.from_pretrained(path, local_files_only=True)


def load_depth_anything_v2(path, checkpoint, network):
    import torch

    constructor = import_module("depth_anything_v2.dpt").DepthAnythingV2
    model = constructor(**network)
    model.load_state_dict(
        torch.load(path / checkpoint, map_location="cpu", weights_only=True)
    )
    return model


LOADERS = {"hf_depth": load_hf_depth, "depth_anything_v2": load_depth_anything_v2}


def load_model(spec, path, backend):
    options = dict(spec)
    loader = LOADERS[options.pop("type")]
    return backend.prepare_model(loader(path, **options).eval())
