"""Per-image transforms. Sizes in recipes are [height, width]."""
from functools import partial

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as tv

from .yolov8_legacy import square_crop_resize


def resize(image, resample, size=None, shortest_edge=None, layout=None):
    if layout == 'chw':
        return tv.resize(torch.from_numpy(np.ascontiguousarray(image)), size or shortest_edge,
                         tv.InterpolationMode(Image.Resampling(resample).name.lower()), antialias=True).numpy()
    if isinstance(image, np.ndarray):
        image = Image.fromarray(np.ascontiguousarray(image))
    if shortest_edge is not None:
        w, h = image.size
        size = (shortest_edge, int(w * shortest_edge / h)) if h < w else (int(h * shortest_edge / w), shortest_edge)
    return image.resize((size[1], size[0]), Image.Resampling(resample))


def center_crop(image, size, rounding="floor", layout=None):
    if isinstance(image, np.ndarray):
        channels_last = image.ndim == 3 and layout != 'chw'
        array = np.moveaxis(image, -1, 0) if channels_last else image
        if rounding == 'nearest':
            crop = tv.center_crop(torch.from_numpy(np.ascontiguousarray(array)), size).numpy()
        else:
            h, w = array.shape[-2:]; ch, cw = size
            pad_h, pad_w = max(ch-h, 0), max(cw-w, 0)
            if pad_h or pad_w:
                array = np.pad(array, [(0, 0)] * (array.ndim - 2) + [((pad_h+1)//2, pad_h//2), ((pad_w+1)//2, pad_w//2)])
            y, x = (array.shape[-2]-ch)//2, (array.shape[-1]-cw)//2
            crop = array[..., y:y+ch, x:x+cw]
        return np.moveaxis(crop, 0, -1) if channels_last else crop
    if rounding == "nearest":
        return tv.center_crop(image, size)
    h, w = size
    x, y = (image.width - w) // 2, (image.height - h) // 2
    return image.crop((x, y, x + w, y + h))


def letterbox(image, size):
    scale = size / max(image.size)
    width, height = (max(1, int(side * scale)) for side in image.size)
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(resized, ((size - width) // 2, (size - height) // 2))
    return canvas


def relative_center_crop(image, fraction):
    side = int(min(image.size) * fraction)
    return center_crop(image, (side, side))


def conditional_crop_resize(pixels, size):
    # The reference operates on CHW floats, with bilinear upsampling after cropping.
    tensor = torch.as_tensor(pixels)
    side = min(size, *tensor.shape[-2:])
    cropped = tv.center_crop(tensor, [side, side])
    if side == size:
        return cropped.numpy()
    return torch.nn.functional.interpolate(cropped[None], (size, size), mode="bilinear", align_corners=False)[0].numpy()


def rescale(pixels, factor):
    return (np.asarray(pixels, dtype=np.float64) * factor).astype(np.float32)


def normalize(pixels, mean, std, axis=-1):
    values = np.asarray(pixels, dtype=np.float32)
    shape = [1] * values.ndim
    shape[axis] = len(mean)
    return (values - np.asarray(mean, np.float32).reshape(shape)) / np.asarray(std, np.float32).reshape(shape)


def fused_normalize(pixels, factor, mean, std, axis=-1):
    return normalize(pixels, np.asarray(mean) / factor, np.asarray(std) / factor, axis)


def to_chw(pixels):
    array = np.asarray(pixels)
    return array[None] if array.ndim == 2 else np.moveaxis(array, -1, 0)


OPERATIONS = {
    "square_crop_resize": square_crop_resize,
    "resize": resize, "letterbox": letterbox, "center_crop": center_crop,
    "relative_center_crop": relative_center_crop,
    "conditional_crop_resize": conditional_crop_resize, "rescale": rescale, "normalize": normalize,
    "rescale_normalize_fused": fused_normalize, "to_chw": to_chw,
    "ensure_rgb": lambda im: im.convert("RGB"), "convert_gray": lambda im: im.convert("L"),
    "cast_float": lambda x: np.asarray(x, dtype=np.float32),
    "affine_pixels": lambda x, divisor, offset: np.asarray(x, dtype=np.float32) / divisor + offset,
    "reverse_channels": lambda x, axis: np.flip(x, axis), "transpose_hw": lambda x: np.swapaxes(x, -2, -1),
}


def build_preprocessor(steps):
    if isinstance(steps, dict):
        if steps["type"] == "hf_image_processor":
            import transformers
            processor = getattr(transformers, steps["processor_class"]).from_dict(steps["config"])
            return lambda images: processor(images=images, return_tensors="pt")["pixel_values"]
        if steps["type"] == "timm_image_transform":
            from timm.data import create_transform
            transform = create_transform(**steps["config"], is_training=False)
            return lambda images: torch.stack([transform(image) for image in images])
        raise ValueError(f"Unknown batch preprocessor: {steps['type']}")
    operations = [partial(OPERATIONS[s['type']], **s.get('kwargs', {})) for s in steps if s.get('enabled', True)]

    def prepare(images):
        batch = []
        for image in images:
            pixels = image
            for operation in operations:
                pixels = operation(pixels)
            batch.append(pixels)
        return torch.from_numpy(np.stack(batch))

    return prepare



def build_transform_preprocessor(transform, runtime):
    """Apply an image transform and move the batch to the runtime device."""
    def prepare(images):
        return runtime.move_batch(torch.stack([transform(image) for image in images]))

    return prepare


def build_hf_image_preprocessor(directory, runtime, options):
    """Apply the model's local Hugging Face processor and transfer its tensors."""
    from transformers import AutoImageProcessor, MobileNetV2ImageProcessor, ViTImageProcessor

    options = dict(options)
    processor_types = {
        "auto": AutoImageProcessor,
        "mobilenet_v2": MobileNetV2ImageProcessor,
        "vit": ViTImageProcessor,
    }
    processor_type = processor_types[options.pop("type", "auto")]
    processor = processor_type.from_pretrained(
        directory, local_files_only=True, **options,
    )

    def prepare(images):
        inputs = processor(images=images, return_tensors="pt")
        return {name: runtime.move_batch(value) for name, value in inputs.items()}

    return prepare


def build_naflex_preprocessor(runtime, options):
    """Build timm patch batches with aspect ratio and padding masks for NaFlexViT."""
    from timm.data import create_naflex_loader

    class ImageBatch:
        def __init__(self, images):
            self.images = images
            self.transform = None

        def __len__(self):
            return len(self.images)

        def __getitem__(self, index):
            return self.transform(self.images[index]), 0

    def prepare(images):
        loader = create_naflex_loader(
            ImageBatch(images),
            batch_size=len(images),
            num_workers=0,
            is_training=False,
            use_prefetcher=True,
            pin_memory=runtime.device.type == "cuda",
            device=runtime.device,
            **options,
        )
        (inputs, _), = loader
        return inputs

    return prepare
