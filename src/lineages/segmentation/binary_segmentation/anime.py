"""AnimeSeg single-image inference and frozen validation preprocessing."""

import hashlib
import random

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as transforms

from .networks.isnet import ISNetDIS


def validation_tensors(rgb, target, sample_id, size, seed=1, synthetic=False):
    derived = int.from_bytes(
        hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()[:4], "big"
    )
    rng = random.Random(derived)
    numpy_rng = np.random.RandomState(derived)
    generator = torch.Generator(device="cpu").manual_seed(derived)
    if synthetic:
        image = torch.from_numpy(np.asarray(rgb, dtype=np.float32).copy()).permute(
            2, 0, 1
        )
        label = torch.from_numpy(
            np.asarray(target, dtype=np.float32).squeeze().copy()
        ).unsqueeze(0)
    else:
        rgb = np.asarray(rgb, dtype=np.float32)[10:-10, 10:-10] / 255
        mask = np.asarray(target, dtype=np.float32)[10:-10, 10:-10] / 255 > 0.3
        image = torch.from_numpy(rgb).permute(2, 0, 1)
        label = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
        combined = torch.cat((image, label))
        height, width = combined.shape[-2:]
        canvas = size + size // 4
        if (height, width) != (canvas, canvas):
            scale = min(canvas / height, canvas / width)
            new_h, new_w = int(height * scale), int(width * scale)
            pad_h, pad_w = canvas - new_h, canvas - new_w
            combined = transforms.resize(combined, [new_h, new_w])
            combined = transforms.pad(
                combined,
                [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2],
            )
        rotated = transforms.rotate(
            combined,
            rng.uniform(-90, 90),
            interpolation=InterpolationMode.BILINEAR,
            fill=[0] * 4,
        )
        top = numpy_rng.randint(0, canvas - size)
        left = numpy_rng.randint(0, canvas - size)
        cropped = rotated[:, top : top + size, left : left + size]
        image, label = cropped[:-1], cropped[-1:]

    low_definition = False
    if rng.randint(0, 1) == 0:
        brightness = rng.choice([rng.uniform(0.4, 0.5), rng.uniform(1, 1.2)])
        contrast = rng.choice([rng.uniform(0.4, 0.5), rng.uniform(1, 1.5)])
        image = transforms.adjust_brightness(image, brightness)
        image = transforms.adjust_contrast(image, contrast)
        low_definition = brightness <= 0.5 and contrast <= 0.5
    if rng.randint(0, 1) == 0 and not low_definition:
        noise = torch.normal(0.0, 0.05, image.shape, generator=generator)
        image = (image + noise).clamp(0, 1)
    return image.contiguous(), (label[0].numpy() >= 0.5).astype(np.uint8)


def load_validation_tensors(dataset, index):
    """Decode a frozen validation sample and apply its deterministic given-seed augmentation."""
    row = dataset.rows[index]
    assets = dataset.assets(index)
    sample_id = row["sample_id"]
    size = dataset.protocol.get("input_size", 640)
    seed = dataset.protocol.get("seed", 1)
    if assets["image_and_mask_float32"]:
        with np.load(
            dataset.root / assets["image_and_mask_float32"][0]["path"]
        ) as data:
            return validation_tensors(
                data["image"], data["mask"], sample_id, size, seed, synthetic=True
            )

    image_path = dataset.root / assets["image"][0]["path"]
    mask_path = dataset.root / assets["mask"][0]["path"]
    pixels = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    target = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if pixels is None or target is None:
        raise RuntimeError(f"Could not decode AnimeSeg pair: {image_path}, {mask_path}")
    return validation_tensors(
        cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB), target, sample_id, size, seed
    )


def load_network(checkpoint, runtime):
    model = ISNetDIS()
    state = load_file(str(checkpoint), device="cpu")
    model.load_state_dict(
        {
            key.removeprefix("net."): value
            for key, value in state.items()
            if key.startswith("net.")
        },
        strict=True,
    )
    return runtime.prepare_model(model).eval()


def prepare_image(image, metadata, size):
    if metadata.get("anime_validation"):
        return torch.from_numpy(image).unsqueeze(0), None
    width, height = image.size
    scale = size / max(width, height)
    resized_width, resized_height = (
        max(1, int(width * scale)),
        max(1, int(height * scale)),
    )
    top, left = (size - resized_height) // 2, (size - resized_width) // 2
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    padded = np.zeros((size, size, 3), np.float32)
    padded[top : top + resized_height, left : left + resized_width] = cv2.resize(
        rgb, (resized_width, resized_height)
    )
    tensor = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0)
    return tensor, (top, left, resized_height, resized_width)


def restore_size(probability, image, geometry):
    if geometry is None:
        return probability
    top, left, height, width = geometry
    cropped = probability[top : top + height, left : left + width]
    return cv2.resize(cropped, image.size)
