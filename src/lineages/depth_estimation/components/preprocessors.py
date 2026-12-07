"""Ordered RGB transforms for checkpoint-specific input recipes."""

import math
from functools import partial

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as vision


def padding(side, factor):
    return int(math.sqrt(side / 2) * factor)


def reflect_pad(x, factor):
    h, w = x.shape[-2:]
    return vision.pad(
        x, [padding(w, factor), padding(h, factor)], padding_mode="reflect"
    )


def resize(x, size, multiple, keep_aspect, mode, align_corners, antialias=True):
    h, w = x.shape[-2:]
    if keep_aspect:
        scale = min((size[0] / h, size[1] / w), key=lambda v: abs(v - 1))
        size = [round(side * scale / multiple) * multiple for side in (h, w)]
    if align_corners:
        return F.interpolate(x[None], size=size, mode=mode, align_corners=True)[0]
    return vision.resize(
        x, size, interpolation=InterpolationMode(mode), antialias=antialias
    )


def resize_floor(x, multiple, mode):
    size = [side // multiple * multiple for side in x.shape[-2:]]
    return vision.resize(x, size, interpolation=InterpolationMode(mode), antialias=True)


def normalize(x, mean, std, factor):
    # Fuse rescaling into the normalization constants as in the reference processor.
    return vision.normalize(
        x.float(), torch.tensor(mean) * (1 / factor), torch.tensor(std) * (1 / factor)
    )


def lower_bound(image, size, multiple):
    height, width = image.shape[:2]
    scale = max(size / height, size / width)
    dims = [
        max(size, round(side * scale / multiple) * multiple) for side in (width, height)
    ]
    return cv2.resize(image, tuple(dims), interpolation=cv2.INTER_CUBIC)


def grid_resize(image, limit, multiple):
    scale = min(1.0, limit / max(image.size))
    size = tuple(
        max(multiple, round(side * scale / multiple) * multiple) for side in image.size
    )
    return image.resize(size, Image.Resampling.BILINEAR)


INPUT = {
    "rgb_tensor": vision.pil_to_tensor,
    "reflect_pad": reflect_pad,
    "resize": resize,
    "resize_floor": resize_floor,
    "rescale": lambda x, factor: x * factor,
    "normalize": normalize,
    "rgb_float64": lambda im, divisor: np.asarray(im) / divisor,
    "opencv_lower_bound": lower_bound,
    "channel_normalize": lambda x, mean, std: (x - np.array(mean)) / np.array(std),
    "chw": lambda x: torch.from_numpy(
        np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)
    ),
    "rgb_chw_float": lambda im, divisor: vision.pil_to_tensor(im).float() / divisor,
    "torch_normalize": vision.normalize,
    "offset": lambda x, value: x + value,
    "batch_half": lambda x: x[None].half(),
    "pil_grid": grid_resize,
    "frame_sequence": lambda im, divisor: (
        np.asarray(im, dtype=np.float32)[None] / divisor
    ),
}


def build(steps):
    functions = []
    for step in steps:
        options = dict(step)
        fn = INPUT[options.pop("type")]
        functions.append(partial(fn, **options))
    return functions
