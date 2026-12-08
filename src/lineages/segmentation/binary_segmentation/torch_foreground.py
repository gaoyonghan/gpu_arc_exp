"""Checkpoint loading and output decoding for native Torch foreground networks."""

import numpy as np
import torch
from PIL import Image, ImageFilter
from safetensors.torch import load_file
from safetensors.torch import load_model as load_safetensors_model
from torch.nn import functional
from torchvision import transforms


def load_model(checkpoint, family, backbone="swin_v1_l", config=None):
    if family == "birefnet":
        from .networks.birefnet import BiRefNet

        config = BiRefNet.config_class.from_dict(config)
        model, info = BiRefNet.from_pretrained(
            checkpoint,
            config=config,
            local_files_only=True,
            output_loading_info=True,
            backbone=backbone,
        )
        if any(
            info.get(key)
            for key in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ):
            raise RuntimeError(f"Incomplete BiRefNet checkpoint load: {info}")
        return model
    if family == "toonout":
        from .networks.birefnet import BiRefNet

        model = BiRefNet(bb_pretrained=False)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(
            {
                key.removeprefix("module._orig_mod."): value
                for key, value in state.items()
            },
            strict=True,
        )
        return model
    if family == "ben":
        from .networks.ben import BEN_Base

        model = BEN_Base()
        model.loadcheckpoints(checkpoint)
        return model
    if family == "ben2":
        from .networks.ben2 import BEN_Base

        # The hub mixin uses this model's config as metadata, while BEN_Base
        # constructs its architecture with fixed parameters.
        model = BEN_Base()
        load_safetensors_model(model, checkpoint / "model.safetensors", strict=False)
        model._hub_mixin_config = config
        return model.eval()
    if family == "rmbg14":
        from .networks.briarmbg import BriaRMBG
        from .networks.MyConfig import RMBGConfig

        config = RMBGConfig(**config)
        model = BriaRMBG(config)
    elif family == "rmbg20":
        from .networks.rmbg20 import BiRefNet

        torch.set_float32_matmul_precision("high")
        config = BiRefNet.config_class.from_dict(config)
        model = BiRefNet._from_config(config)
    else:
        raise ValueError(f"Unknown foreground model family {family}")
    model.load_state_dict(load_file(str(checkpoint / "model.safetensors")), strict=True)
    return model


def rmbg14_input(image, size):
    tensor = torch.tensor(np.asarray(image.convert("RGB")), dtype=torch.float32)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    resized = functional.interpolate(tensor, size=(size, size), mode="bilinear")
    return resized.to(torch.uint8) / 255 - 0.5


def resize_plane(tensor, image, align_corners=False):
    return functional.interpolate(
        tensor.float(),
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=align_corners,
    )[0, 0]


def normalized_mask(tensor, blur_radius=0):
    low, high = tensor.aminmax()
    if not torch.isfinite(torch.stack((low, high))).all():
        raise ValueError("Model returned a non-finite foreground plane")
    normalized = (
        (tensor - low) / (high - low)
        if float(high - low) > 0
        else torch.zeros_like(tensor)
    )
    mask = Image.fromarray(normalized.mul(255).clamp(0, 255).byte().cpu().numpy())
    if blur_radius:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return np.asarray(mask, np.float32) / 255


def round_alpha(plane):
    return (
        plane.mul(255).clamp(0, 255).round().byte().cpu().numpy().astype(np.float32)
        / 255
    )


def pil_resize_alpha(probability, image):
    mask = transforms.ToPILImage()(probability[0, 0].cpu())
    return np.asarray(mask.resize(image.size), np.float32) / 255
