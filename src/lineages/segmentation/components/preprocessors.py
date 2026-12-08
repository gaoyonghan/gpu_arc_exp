"""Build preprocessing from the parameters in the model recipe."""

from functools import partial
from pathlib import Path

import numpy as np
from PIL import ImageOps


def segformer_image_processor(**kwargs):
    from transformers import SegformerImageProcessor

    return SegformerImageProcessor(**kwargs)


def hf_image_processor(processor_class, **config):
    import transformers

    return getattr(transformers, processor_class)(**config)


def oneformer_processor(model_path, tokenizer_path, **config):
    from transformers import AutoTokenizer, OneFormerImageProcessor, OneFormerProcessor

    resource_path = Path(model_path) / tokenizer_path
    processor = OneFormerImageProcessor(**dict(config, repo_path=str(resource_path)))
    tokenizer = AutoTokenizer.from_pretrained(resource_path, local_files_only=True)
    return OneFormerProcessor(image_processor=processor, tokenizer=tokenizer)


def area_resize(images, *, size, mean, std):
    import cv2
    import torch

    pixels = []
    for image in images:
        image = ImageOps.exif_transpose(image)
        resized = cv2.resize(
            np.asarray(image), tuple(size), interpolation=cv2.INTER_AREA
        )
        normalized = (resized.astype(np.float32) / 255.0 - mean) / std
        pixels.append(normalized.transpose(2, 0, 1))
    return {"pixel_values": torch.from_numpy(np.asarray(pixels, dtype=np.float32))}


def build_preprocessor(spec, model_path=None):
    (step,) = spec["pixels"]
    options = step.get("kwargs", {})
    kind = step["type"]
    if kind == "area_resize":
        return None, partial(area_resize, **options)
    if kind == "oneformer_processor":
        processor = oneformer_processor(model_path, **options)
    elif kind == "hf_image_processor":
        processor = hf_image_processor(**options)
    elif kind == "segformer_image_processor":
        processor = segformer_image_processor(**options)
    else:
        raise KeyError(kind)

    def preprocess(images):
        if spec.get("exif_transpose"):
            images = list(map(ImageOps.exif_transpose, images))
        arguments = dict(spec.get("arguments", {}))
        if kind == "oneformer_processor":
            arguments["task_inputs"] = ["semantic"] * len(images)
        return processor(images=images, return_tensors="pt", **arguments)

    return processor, preprocess
