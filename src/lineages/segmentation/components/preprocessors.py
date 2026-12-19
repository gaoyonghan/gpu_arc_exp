"""Composable image, prompt, volume and video transforms. Sizes are (height, width)."""

import random

import cv2
import numpy as np
import torch
import transformers
from PIL import Image, ImageOps
from torch.nn.functional import interpolate

from src.runtime.tensorflow_backend import tf

from ..contracts import operations

try:
    from monai.data import MetaTensor
    from monai.transforms import (
        Compose,
        CropForegroundd,
        Invertd,
        Orientationd,
        ScaleIntensityRanged,
        Spacingd,
    )
except ImportError:
    MetaTensor = None

try:
    import nibabel
except ImportError:
    nibabel = None


def as_array(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def convert_color(value, mode=None, order=None, axis=-1, exif_transpose=False):
    if exif_transpose:
        value = ImageOps.exif_transpose(value)
    if mode:
        if not isinstance(value, Image.Image):
            value = Image.fromarray(np.asarray(value))
        value = value.convert(mode)
    if order is not None:
        value = np.asanyarray(value)
        if value.shape[axis] != len(order):
            raise ValueError("Input channels do not match the configured band order")
        value = value.take(order, axis=axis)
    return value


def convert_dtype(value, dtype):
    if hasattr(value, "detach"):
        return value.to(getattr(torch, dtype))
    return np.asarray(value, dtype=dtype)


def reshape(value, squeeze=None, unsqueeze=None, shape=None):
    if not hasattr(value, "detach"):
        value = np.asarray(value)
    if shape is not None:
        value = value.reshape(shape)
    if squeeze is not None:
        axes = [squeeze] if isinstance(squeeze, int) else squeeze
        for axis in sorted({a % value.ndim for a in axes}, reverse=True):
            if value.shape[axis] != 1:
                raise ValueError(f"Cannot squeeze {value.shape} at axis {axis}")
            value = value.squeeze(axis)
    if unsqueeze is not None:
        value = (
            value.unsqueeze(unsqueeze)
            if hasattr(value, "detach")
            else np.expand_dims(value, unsqueeze)
        )
    return value


def transpose(value, axes):
    return (
        value.permute(*axes) if hasattr(value, "detach") else np.transpose(value, axes)
    )


def normalize(
    value,
    scale=1.0,
    offset=0.0,
    divisor=1.0,
    mean=0.0,
    std=1.0,
    axis=-1,
    method="standard",
    percentiles=None,
    invalid_value=None,
    implementation="numpy",
    device=None,
    stats_dtype="float32",
):
    if implementation == "torch":
        if method != "standard" or not divisor:
            raise ValueError(
                "Torch normalization requires standard mode and a nonzero divisor"
            )
        data = torch.as_tensor(value, dtype=torch.float32, device=device)
        if invalid_value is not None:
            data = torch.nan_to_num(
                data, nan=invalid_value, posinf=invalid_value, neginf=invalid_value
            )
        scaled = data / divisor * scale + offset
        if np.isscalar(mean) and np.isscalar(std) and mean == 0 and std == 1:
            return scaled
        shape = [1] * data.ndim
        shape[axis] = -1
        average = torch.as_tensor(
            mean, device=device, dtype=getattr(torch, stats_dtype)
        ).reshape(shape)
        deviation = torch.as_tensor(std, device=device, dtype=average.dtype).reshape(
            shape
        )
        if (deviation == 0).any():
            raise ValueError("Invalid normalization divisor")
        return ((scaled - average) / deviation).float()
    if implementation != "numpy":
        raise ValueError(implementation)
    data = as_array(value).astype(np.float32, copy=False)
    if invalid_value is not None:
        if np.ma.isMaskedArray(value):
            data = value.filled(invalid_value).astype(np.float32)
        data = np.nan_to_num(
            data, nan=invalid_value, posinf=invalid_value, neginf=invalid_value
        )
    if not np.isfinite(data).all():
        raise ValueError("Non-finite input")
    if method in ("percentile", "minmax"):
        low, high = (
            np.percentile(data, percentiles)
            if method == "percentile"
            else (data.min(), data.max())
        )
        if high <= low:
            return np.zeros_like(data)
        return np.clip((data - np.float32(low)) / np.float32(high - low), 0, 1)
    if method != "standard":
        raise ValueError(method)

    def channels(x):
        arr = np.asarray(x, dtype=stats_dtype)
        shape = [1] * data.ndim
        shape[axis] = arr.size
        return arr.reshape(shape)

    if divisor == 0 or np.any(np.asarray(std) == 0):
        raise ValueError("Invalid normalization divisor")
    result = ((data / divisor * scale + offset) - channels(mean)) / channels(std)
    return result.astype(np.float32, copy=False)


def resize(
    value,
    size=None,
    *,
    shortest_edge=None,
    longest_edge=None,
    divisor=1,
    rounding="round",
    interpolation="bilinear",
    implementation="pil",
    align_corners=False,
    context=None,
):
    if size == "original":
        size = context.size[-2:]
    if size is None:
        h, w = as_array(value).shape[:2]
        ratio = shortest_edge / min(h, w) if shortest_edge else longest_edge / max(h, w)
        if longest_edge:
            ratio = min(ratio, longest_edge / max(h, w))
        fn = {"round": round, "floor": int}[rounding]
        size = [max(1, fn(x * ratio / divisor)) * divisor for x in (h, w)]
    h, w = [size, size] if isinstance(size, int) else size
    if implementation == "torch":
        tensor = (
            value
            if isinstance(value, torch.Tensor)
            else torch.tensor(np.ascontiguousarray(value))
        )
        tensor = tensor.float()
        opts = (
            {}
            if interpolation.startswith("nearest") or interpolation == "area"
            else {"align_corners": align_corners}
        )
        result = interpolate(
            tensor.reshape(-1, 1, *tensor.shape[-2:]),
            size=(h, w),
            mode=interpolation,
            **opts,
        )
        return result.reshape(*tensor.shape[:-2], h, w)
    if implementation == "tensorflow":
        if tf is None:
            raise ImportError("The TensorFlow backend requires tensorflow")

        return tf.image.resize(np.asarray(value), (h, w), method=interpolation)
    if implementation == "cv2":
        flag = {
            "area": cv2.INTER_AREA,
            "bilinear": cv2.INTER_LINEAR,
            "nearest": cv2.INTER_NEAREST,
            "bicubic": cv2.INTER_CUBIC,
        }[interpolation]
        return cv2.resize(as_array(value), (w, h), interpolation=flag)
    if implementation != "pil":
        raise ValueError(implementation)
    image = (
        value if isinstance(value, Image.Image) else Image.fromarray(as_array(value))
    )
    return image.resize((w, h), Image.Resampling[interpolation.upper()])


def pad(image, padding, value=0):
    top, left, bottom, right = padding
    data = np.asarray(image)
    return np.pad(
        data,
        [(top, bottom), (left, right)] + [(0, 0)] * (data.ndim - 2),
        constant_values=value,
    )


def letterbox(image, *, context, size, stride=None, value=0, rounding="round"):
    h, w = context.size
    ratio = size / max(h, w)
    fn = {"round": round, "floor": int}[rounding]
    rh, rw = max(1, fn(h * ratio)), max(1, fn(w * ratio))
    dh, dw = size - rh, size - rw
    if stride:
        dh, dw = dh % stride, dw % stride
    top, left = dh // 2, dw // 2
    context.geometry.update(
        crop=(top, left, rh, rw), gain=ratio, padded=(rh + dh, rw + dw)
    )
    data = resize(image, size=(rh, rw), implementation="cv2")
    return pad(data, (top, left, dh - top, dw - left), value)


def crop(image, *, context, unpad=False, box=None):
    if unpad:
        if "crop" not in context.geometry:
            return image
        box = context.geometry["crop"]
    top, left, h, w = box
    return as_array(image)[top : top + h, left : left + w]


def prepare_text(_, *, context, default=None):
    text = context.sample.metadata.get("text_prompt", default)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Nonempty text_prompt required")
    return text


def prepare_boxes(
    _, *, context, optional=False, oracle_padding=0, rng=None, format="xyxy"
):
    data = context.sample.metadata
    if optional and "boxes_xyxy" not in data:
        return None
    boxes = np.asarray(data.get("boxes_xyxy"), dtype=np.float32)
    if boxes.shape == (0,):
        context.empty = True
        return []
    h, w = context.size
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 4
        or not np.isfinite(boxes).all()
        or np.any(boxes[:, 2:] <= boxes[:, :2])
        or np.any(boxes[:, :2] < 0)
        or np.any(boxes[:, 2:] > [w, h])
    ):
        raise ValueError(
            "boxes_xyxy must contain valid image coordinates in an N by 4 array"
        )
    if oracle_padding and data.get("prompt_source") == "ground_truth_oracle":
        padded = []
        for x, y, r, b in boxes:
            lpad, rpad, tpad, bpad = (rng.randint(0, oracle_padding) for _ in range(4))
            padded.append(
                [
                    max(0, int(x) - lpad),
                    max(0, int(y) - tpad),
                    min(w - 1, int(r) + rpad),
                    min(h - 1, int(b) + bpad),
                ]
            )
        return padded
    if format == "normalized_cxcywh":
        return [
            [(x + r) / (2 * w), (y + b) / (2 * h), (r - x) / w, (b - y) / h]
            for x, y, r, b in boxes
        ]
    return boxes.tolist()


def prepare_video(value, *, context):
    video = np.asarray(value)
    if (
        not video.size
        or not np.isfinite(video).all()
        or video.min() < 0
        or video.max() > 255
    ):
        raise ValueError("Video expects TYX intensities in [0,255]")
    if len(context.sample.metadata.get("original_indices", video)) != len(video):
        raise ValueError("Frame indices must match video length")
    return video.astype(np.uint8, copy=False)


def prepare_mask(_, *, context, classes):
    mask = np.asarray(context.sample.metadata.get("prompt_masks"))
    if mask.shape != context.size[1:] or set(np.unique(mask)) - {0} != set(classes):
        raise ValueError(
            f"First-frame mask must match frames and contain classes {classes}"
        )
    return {label: mask == label for label in classes}


def transform_volume(value, *, context, crop_margin, spacing_xyz_mm, hu_min, hu_max):
    if MetaTensor is None:
        raise ImportError("Volume transforms require MONAI")

    metadata = context.sample.metadata
    affine = metadata.get("affine")
    if affine is None and metadata.get("image_path"):
        if nibabel is None:
            raise ImportError("Reading an affine from a NIfTI file requires nibabel")

        affine = nibabel.load(metadata["image_path"]).affine
    if affine is None and metadata.get("spacing_zyx") is not None:
        affine = np.diag([*reversed(metadata["spacing_zyx"]), 1.0])
    if np.shape(affine) != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Expected an XYZ affine or spacing_zyx")
    transform = Compose(
        [
            CropForegroundd(
                keys="image", source_key="image", margin=crop_margin, allow_smaller=True
            ),
            Spacingd(
                keys="image", pixdim=spacing_xyz_mm, mode="bilinear", align_corners=True
            ),
            ScaleIntensityRanged(
                keys="image",
                a_min=hu_min,
                a_max=hu_max,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
            Orientationd(keys="image", axcodes="RAS"),
        ]
    )
    volume = MetaTensor(
        np.ascontiguousarray(value.transpose(2, 1, 0)[None], dtype=np.float32),
        affine=np.array(affine),
    )
    transformed = transform({"image": volume})
    context.geometry.update(
        transformed=transformed,
        restore=Invertd(
            keys="pred",
            orig_keys="image",
            transform=transform,
            nearest_interp=True,
            to_tensor=True,
        ),
    )
    return transformed["image"]


def _processor(
    root,
    processor_class,
    config,
    wrapper=None,
    tokenizer_class=None,
    tokenizer_path=None,
):
    args = {}
    if tokenizer_path:
        path = root / tokenizer_path
        if "repo_path" in config:
            config = dict(config, repo_path=str(path))
        args["tokenizer"] = getattr(transformers, tokenizer_class).from_pretrained(
            path, local_files_only=True
        )
    image = getattr(transformers, processor_class)(**config)
    return (
        getattr(transformers, wrapper)(image_processor=image, **args)
        if wrapper
        else image
    )


def hf_processor(image, *, context, processor, arguments):
    context.processor = processor
    prompts = {k: [v] for k, v in context.inputs.items()}
    return dict(processor(images=[image], return_tensors="pt", **prompts, **arguments))


OPERATIONS = {
    fn.__name__: fn
    for fn in (
        convert_color,
        resize,
        pad,
        letterbox,
        crop,
        normalize,
        transpose,
        convert_dtype,
        reshape,
        prepare_text,
        prepare_boxes,
        prepare_mask,
        transform_volume,
        prepare_video,
        hf_processor,
    )
}

WITH_CONTEXT = (
    resize,
    letterbox,
    crop,
    prepare_text,
    prepare_boxes,
    prepare_mask,
    prepare_video,
    transform_volume,
    hf_processor,
)


def build_preprocessor(spec, root, model, device=None):
    branches = {}
    # Prompt branches feed the image processor, regardless of JSON key order.
    for key in sorted(spec, key=lambda k: k == "pixels"):
        steps = spec[key]
        branch = branches[key] = []
        for fn, kw in operations(steps, OPERATIONS):
            if fn == hf_processor:
                args = kw.pop("arguments", {})
                kw = {"processor": _processor(root, **kw), "arguments": args}
            elif fn == normalize and kw.get("implementation") == "torch":
                kw["device"] = device
            elif fn == prepare_boxes:
                kw["rng"] = random.Random(kw.pop("seed", None))
            elif fn == resize and kw.pop("use_input_shape", False):
                shape = model.get_inputs()[0].shape[-2:]
                if all(isinstance(x, int) and x > 0 for x in shape):
                    kw["size"] = shape
            branch.append((fn, kw))

    def preprocess(context):
        sample = context.sample
        for name, branch in branches.items():
            value = sample.image
            if not (
                name == "pixels"
                and sample.metadata.get("image_encoding") == "float32_rgb_chw_0_1"
            ):
                for fn, kw in branch:
                    value = (
                        fn(value, context=context, **kw)
                        if fn in WITH_CONTEXT
                        else fn(value, **kw)
                    )
                    if context.empty:
                        return
            if isinstance(value, dict) and context.processor is not None:
                context.inputs.clear()
                context.inputs.update(value)
            else:
                context.inputs[name] = value

    return preprocess
