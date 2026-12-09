"""Compose RGB preprocessing operations in the order declared by the model recipe."""

from functools import partial

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as vision


def resize(tensor, size, multiple, keep_aspect, mode, align_corners):
    if keep_aspect:
        height, width = tensor.shape[-2:]
        scale = min(
            (size[0] / height, size[1] / width), key=lambda value: abs(value - 1)
        )
        size = [round(side * scale / multiple) * multiple for side in (height, width)]
    if align_corners:
        return F.interpolate(tensor[None], size=size, mode=mode, align_corners=True)[0]
    return vision.resize(
        tensor, size, interpolation=InterpolationMode(mode), antialias=True
    )


def resize_floor(tensor, multiple, mode):
    size = [side // multiple * multiple for side in tensor.shape[-2:]]
    if min(size) == 0:
        raise ValueError(f"Image height and width must be at least {multiple} pixels")
    return vision.resize(
        tensor, size, interpolation=InterpolationMode(mode), antialias=True
    )


def rescale(tensor, factor):
    return tensor.float() * factor


def normalize(tensor, mean, std, factor):
    return vision.normalize(
        tensor.float(),
        torch.tensor(mean) * (1 / factor),
        torch.tensor(std) * (1 / factor),
    )


def rgb_float64(image, divisor):
    return np.asarray(image) / divisor


def opencv_lower_bound(image, size, multiple):
    import cv2

    height, width = image.shape[:2]
    scale = max(size / height, size / width)
    dimensions = [
        max(size, round(side * scale / multiple) * multiple) for side in (width, height)
    ]
    return cv2.resize(image, tuple(dimensions), interpolation=cv2.INTER_CUBIC)


def channel_normalize(image, mean, std):
    return (image - np.asarray(mean)) / np.asarray(std)


def chw(image):
    return torch.from_numpy(
        np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
    )


OPERATIONS = {
    "rgb_tensor": vision.pil_to_tensor,
    "resize": resize,
    "resize_floor": resize_floor,
    "rescale": rescale,
    "normalize": normalize,
    "rgb_float64": rgb_float64,
    "opencv_lower_bound": opencv_lower_bound,
    "channel_normalize": channel_normalize,
    "chw": chw,
}


def build_preprocessor(spec):
    steps = []
    for step in spec:
        options = dict(step)
        steps.append(partial(OPERATIONS[options.pop("type")], **options))

    def preprocess(image):
        for operation in steps:
            image = operation(image)
        return image

    return preprocess
