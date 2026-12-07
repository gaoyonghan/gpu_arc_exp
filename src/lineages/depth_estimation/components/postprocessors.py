"""Recover a depth map on the original RGB grid."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as vision

from .preprocessors import padding


def torch_resize(depth, image, mode, align_corners):
    return F.interpolate(
        depth[None, None],
        (image.height, image.width),
        mode=mode,
        align_corners=align_corners,
    )[0, 0]


def restore(output, index, image, steps):
    value = output
    for step in steps:
        kind = step["type"]
        if kind == "sample_field":
            value = value[step["name"]][index]
        elif kind == "sample":
            value = value[index]
        elif kind == "scale_by_fov":
            fov = output[step["field"]][index]
            focal = 0.5 * image.width / torch.tan(0.5 * torch.deg2rad(fov))
            value = value * image.width / focal
        elif kind == "resize_to_rgb":
            value = torch_resize(value, image, step["mode"], step["align_corners"])
        elif kind == "remove_padding":
            h, w = image.height, image.width
            ph, pw = padding(h, step["factor"]), padding(w, step["factor"])
            canvas = vision.resize(
                value[None],
                [h + 2 * ph, w + 2 * pw],
                InterpolationMode.BICUBIC,
                antialias=False,
            )
            value = canvas[0, ph : ph + h, pw : pw + w]
        elif kind == "inverse":
            value = 1.0 / value.clamp(step["minimum"], step["maximum"])
        else:
            options = {k: v for k, v in step.items() if k != "type"}
            value = OUTPUT[kind](value, image, **options)
    return value.float().cpu().numpy() if isinstance(value, torch.Tensor) else value


OUTPUT = {
    "field": lambda x, image, name: x[name],
    "attribute": lambda x, image, name: getattr(x, name),
    "batch_item": lambda x, image, index: x[index],
    "channel": lambda x, image, index: x[..., index],
    "channel_mean": lambda x, image: x.mean(axis=-1),
    "pil_resize": lambda x, image, mode: np.asarray(
        Image.fromarray(x).resize(image.size, Image.Resampling[mode.upper()])
    ),
}
