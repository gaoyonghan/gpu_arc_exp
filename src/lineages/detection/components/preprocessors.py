"""Detection input operations; sizes are (height, width), pads are (l,t,r,b).

These are independently callable building blocks. The caller chooses rounding,
backend and order; it may keep using a native processor for the same steps.
"""

from dataclasses import dataclass
import math
from importlib.util import find_spec

# ONNX-only environments execute the NumPy operations without installing PyTorch.
if find_spec("torch") is not None:
    import torch
    from torchvision.transforms.functional import InterpolationMode, resize as tv_resize
    import torch.nn.functional as F

import numpy as np
from PIL import Image, ImageOps

from ....data.detection_inputs import DetectionInputs
from .text_operations import (
    build_grounding_caption,
    dino_label,
)
from .text_operations import batches, canonicalize_label

from .registry import apply_steps


@dataclass(frozen=True)
class Geometry:
    original_hw: tuple
    resized_hw: tuple
    canvas_hw: tuple
    pad_ltrb: tuple
    # Native inverse may use unrounded scale and fractional half padding.
    ratio_pad: tuple

    @property
    def gain_xy(self):
        h, w = self.original_hw
        return self.resized_hw[1] / w, self.resized_hw[0] / h


def resize_hw(
    hw,
    *,
    size=None,
    shortest_edge=None,
    longest_edge=None,
    canvas=None,
    rounding="floor",
    divisor=1,
    use_inverse_ratio=False,
    cap_canvas=True,
    portrait_uses_raw_size=False,
):
    """Resolve fixed, short-side/capped, or fit-to-canvas resize geometry."""
    h, w = hw
    if size is not None:
        nh, nw = size
    elif shortest_edge is not None:
        short, long = sorted(hw)
        n = shortest_edge
        raw_n = n
        if longest_edge is not None and long * n / short > longest_edge:
            raw_n = longest_edge * short / long
            n = round(raw_n)
        other = int(raw_n * long / short)
        if n == short and not (portrait_uses_raw_size and w < h):
            other = long
        nh, nw = (n, other) if h < w else (other, n)
    else:
        ch, cw = canvas
        ratio = max(h / ch, w / cw)
        scale = min(ch / h, cw / w)
        fn = {
            "floor": math.floor,
            "ceil": math.ceil,
            "nearest": round,
            "half_down": lambda x: math.ceil(x - 0.5),
        }[rounding]
        fh, fw = (h / ratio, w / ratio) if use_inverse_ratio else (h * scale, w * scale)
        nh, nw = fn(fh), fn(fw)
        if cap_canvas:
            nh, nw = min(nh, ch), min(nw, cw)
    return nh // divisor * divisor, nw // divisor * divisor


def resize(image, hw, *, backend="pil", interpolation="bilinear", antialias=False):
    h, w = hw
    if backend == "pil":
        return image.resize((w, h), Image.Resampling[interpolation.upper()])
    if backend == "cv2":
        import cv2

        mode = {
            "bilinear": cv2.INTER_LINEAR,
            "area": cv2.INTER_AREA,
            "bicubic": cv2.INTER_CUBIC,
        }[interpolation]
        return cv2.resize(image, (w, h), interpolation=mode)
    if backend == "torchvision":

        return tv_resize(
            image,
            [h, w],
            interpolation=InterpolationMode(interpolation),
            antialias=antialias,
        )
    if backend == "torch":

        return F.interpolate(
            image[None],
            size=(h, w),
            mode=interpolation,
            align_corners=False,
            antialias=antialias,
        )[0]
    raise ValueError(f"Unsupported resize backend: {backend}")


def letterbox(
    image, canvas, *, stride=32, auto=False, scaleup=True, center=True, value=114
):
    """OpenCV HWC resize + border. Keep both geometric and native scale data."""
    import cv2

    h, w = image.shape[:2]
    ch, cw = canvas
    r = min(ch / h, cw / w) if scaleup else min(1, ch / h, cw / w)
    nh, nw = round(h * r), round(w * r)
    dh, dw = ch - nh, cw - nw
    if auto:
        dh, dw = dh % stride, dw % stride
    dx, dy = (dw / 2, dh / 2) if center else (0.0, 0.0)
    l, t = round(dx - 0.1), round(dy - 0.1)
    pads = (l, t, dw - l, dh - t)
    if (h, w) != (nh, nw):
        image = resize(image, (nh, nw), backend="cv2")
    out = cv2.copyMakeBorder(
        image, t, dh - t, l, dw - l, cv2.BORDER_CONSTANT, value=(value,) * 3
    )
    return out, Geometry((h, w), (nh, nw), out.shape[:2], pads, ((r, r), (dx, dy)))


def pad(image, canvas, *, value=0, center=False, axes=(-2, -1)):
    """Constant pad on two spatial axes of a numpy array or torch tensor."""
    ay, ax = (a % image.ndim for a in axes)
    h, w = image.shape[ay], image.shape[ax]
    dh, dw = canvas[0] - h, canvas[1] - w
    if dh < 0 or dw < 0:
        raise ValueError("canvas is smaller than the input")
    t, l = (dh // 2, dw // 2) if center else (0, 0)
    shape = list(image.shape)
    shape[ay], shape[ax] = canvas
    out = (
        np.full(shape, value, dtype=image.dtype)
        if isinstance(image, np.ndarray)
        else image.new_full(shape, value)
    )
    region = [slice(None)] * image.ndim
    region[ay], region[ax] = slice(t, t + h), slice(l, l + w)
    out[tuple(region)] = image
    return out, (l, t, dw - l, dh - t)


def valid_mask(canvas_hw, pad_ltrb, *, dtype=np.int64):
    l, t, r, b = pad_ltrb
    h, w = canvas_hw
    out = np.zeros(canvas_hw, dtype=dtype)
    out[t : h - b, l : w - r] = 1
    return out


def layout(image, source="HWC", target="CHW"):
    perm = tuple(source.index(c) for c in target)
    return (
        image.permute(perm) if hasattr(image, "permute") else np.transpose(image, perm)
    )


def reverse_channels(image, axis=-1):
    return (
        np.flip(image, axis) if isinstance(image, np.ndarray) else image.flip((axis,))
    )


def stack(images, *, backend="torch", dtype=None, device=None):
    if backend == "numpy":
        return (
            np.stack(images).astype(dtype, copy=False)
            if dtype is not None
            else np.stack(images)
        )
    if backend != "torch":
        raise ValueError(f"Unsupported stack backend: {backend}")

    if isinstance(images[0], torch.Tensor):
        out = torch.stack(images)
    else:
        out = torch.from_numpy(np.ascontiguousarray(np.stack(images)))
    return out.to(device=device, dtype=dtype)


def rescale(image, factor, *, divisor=None):
    """Torch preserves inference dtype. HF's slow NumPy path uses float64 multiplication."""
    if divisor is not None:
        return image / divisor
    if isinstance(image, np.ndarray):
        return (image.astype(np.float64) * factor).astype(np.float32)
    return image * factor


def normalize(image, mean, std, *, axis=-1, fused_factor=None):
    shape = [1] * image.ndim
    shape[axis] = len(mean)
    if isinstance(image, np.ndarray):
        image = image.astype(np.float32, copy=False)
        mu, sigma = (np.asarray(a, np.float32).reshape(shape) for a in (mean, std))
    else:
        if not image.is_floating_point():
            image = image.float()
        mu, sigma = (image.new_tensor(a).reshape(shape) for a in (mean, std))
    if fused_factor is not None:
        mu, sigma = mu / fused_factor, sigma / fused_factor
    return (image - mu) / sigma


def chw_uint8(image):
    return layout(torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)))


def resize_tensor(image, *, interpolation, antialias, **geometry):
    hw = resize_hw(image.shape[-2:], **geometry)
    return resize(image, hw, backend="torchvision", interpolation=interpolation, antialias=antialias)


def batch_pixels(images, steps, pixel_mask, *, pad_batch=False):
    pixels = [apply_steps(image, steps) for image in images]
    if not (pixel_mask or pad_batch):
        return {"pixel_values": stack(pixels)}
    canvas = tuple(map(max, zip(*(pixel.shape[-2:] for pixel in pixels))))
    padded, borders = zip(*(pad(pixel, canvas) for pixel in pixels))
    batch = {"pixel_values": stack(padded)}
    if pixel_mask:
        batch["pixel_mask"] = stack([valid_mask(canvas, border) for border in borders])
    return batch


def aspect_order(records, image_hw):
    ordered = sorted(records, key=lambda r: r.get("sort_key", r["file_name"]))
    ratios = [h / w for h, w in map(image_hw, ordered)]
    return [ordered[i] for i in np.argsort(ratios)]


def rect_batch_hw(shapes, size, stride, padding=0.5):
    ratios = [h / w for h, w in shapes]
    factors = (min(1, max(ratios)), min(1, 1 / min(ratios)))
    return tuple(math.ceil(f * size / stride + padding) * stride for f in factors)


def autoshape_batch_hw(shapes, size, stride):
    shapes = [
        (int(h * (size / max(h, w))), int(w * (size / max(h, w)))) for h, w in shapes
    ]
    return tuple(math.ceil(max(axis) / stride) * stride for axis in zip(*shapes))


def camera_input(hw, intrinsics=None):
    if intrinsics is not None:
        return np.asarray(intrinsics, dtype=np.float32)
    h, w = hw
    f = max(hw)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float32)


def camera_affine(intrinsics, *, gain_xy=(1, 1), offset_xy=(0, 0)):
    K = intrinsics.copy()
    sx, sy = gain_xy
    dx, dy = offset_xy
    K[..., 0, 0] *= sx
    K[..., 1, 1] *= sy
    K[..., 0, 2] = K[..., 0, 2] * sx + dx
    K[..., 1, 2] = K[..., 1, 2] * sy + dy
    return K


def template_prompts(categories, templates):
    return [
        [canonicalize_label(t.format(c["name"])) for c in categories] for t in templates
    ]


def task_and_classes(categories, batch_size):
    labels = [dino_label(c["name"]) for c in categories]
    return (
        ["Detect " + ", ".join(labels) + "."] * batch_size,
        labels * batch_size,
        [len(labels)] * batch_size,
    )


def tokenize(tokenizer, text, **options):
    return tokenizer(text, **options)


def select_inputs(inputs, names):
    return {name: inputs[name] for name in names}


def graph_mask(shape, dtype=np.int64):
    return np.ones(shape, dtype=dtype)


def clip_pixels(image, minimum=0, maximum=255):
    return (
        np.clip(image, minimum, maximum)
        if isinstance(image, np.ndarray)
        else image.clamp(minimum, maximum)
    )


def resize_image(image, *, interpolation, **size):
    hw = resize_hw((image.height, image.width), **size)
    return np.asarray(resize(image, hw, interpolation=interpolation))


def chw_float(image):


    return layout(torch.from_numpy(np.array(image, copy=True))).float()


def resize_to_canvas(image, *, canvas, interpolation, antialias=False):
    hw = resize_hw(image.shape[-2:], canvas=canvas, use_inverse_ratio=True)
    return resize(image, hw, backend="torch", interpolation=interpolation, antialias=antialias)


def pad_to_canvas(image, *, canvas, value=0):
    return pad(image, canvas, value=value)[0]


def rescale_graph_pixels(pixels, *, dtype, divisor):
    return pixels.astype(dtype) / dtype(divisor)


OPERATIONS = {
    fn.__name__: fn
    for fn in (
        chw_float,
        rescale_graph_pixels,
        batch_pixels,
        chw_uint8,
        resize_tensor,
        resize_to_canvas,
        pad_to_canvas,
        resize_image,
        resize_hw,
        resize,
        pad,
        valid_mask,
        layout,
        stack,
        rescale,
        normalize,
        reverse_channels,
        letterbox,
        aspect_order,
        rect_batch_hw,
        clip_pixels,
        camera_input,
        camera_affine,
        select_inputs,
        autoshape_batch_hw,
        graph_mask,
        tokenize,
        template_prompts,
        task_and_classes,
    )
}
OPERATIONS.update(
    read_rgb=DetectionInputs.load,
    exif_transpose=ImageOps.exif_transpose,
    caption_spans=build_grounding_caption,
    prompt_chunks=batches,
)


@dataclass
class PreprocessSample:
    """One image and the geometry accumulated while preparing its pixels."""

    pixels: object
    original_hw: tuple
    resized_hw: tuple
    geometry: Geometry | None = None
    pre_letterbox_hw: tuple | None = None


@dataclass(frozen=True)
class PreprocessContext:
    """Runtime facts shared by configured image and batch operations."""

    canvas: tuple
    model: object
    device: object
    dtype: object
    samples: tuple = ()


def fixed_canvas(shapes, *, size, model=None):
    return (size, size) if isinstance(size, int) else tuple(size)


def rect_model_canvas(shapes, *, size, model, padding=0.5):
    return rect_batch_hw(shapes, size, int(model.stride), padding=padding)


def autoshape_model_canvas(shapes, *, size, model):
    return autoshape_batch_hw(shapes, size, int(model.stride))


def model_input_canvas(shapes, *, model):
    return tuple(model.canvas)


def image_array(sample, *, context):
    sample.pixels = np.asarray(sample.pixels)
    sample.resized_hw = tuple(sample.pixels.shape[:2])
    return sample


def image_to_tensor(sample, *, context, device=True):
    import torch

    sample.pixels = torch.from_numpy(np.array(sample.pixels, copy=True))
    if device:
        sample.pixels = sample.pixels.to(context.device)
    sample.resized_hw = tuple(sample.pixels.shape[:2])
    return sample


def image_float(sample, *, context):
    sample.pixels = sample.pixels.float()
    return sample


def image_resize(sample, *, context, size=None, rounding="floor", divisor=1,
                 use_inverse_ratio=False, cap_canvas=True, interpolation="bilinear",
                 backend="cv2", antialias=False):
    target = resize_hw(sample.pixels.shape[-2:] if hasattr(sample.pixels, "permute")
                       else sample.pixels.shape[:2], size=size, canvas=context.canvas,
                       rounding=rounding, divisor=divisor,
                       use_inverse_ratio=use_inverse_ratio, cap_canvas=cap_canvas)
    sample.pixels = resize(sample.pixels, target, backend=backend,
                           interpolation=interpolation, antialias=antialias)
    sample.resized_hw = tuple(target)
    return sample



def image_resize_to_side(sample, *, context, size, resize_kwargs=None,
                         downsample=None, upsample=None, skip_when_max_equal=True):
    """Resize to a configured square side, selecting interpolation by scale direction."""
    h, w = sample.pixels.shape[:2]
    if skip_when_max_equal and size == max(h, w):
        sample.pre_letterbox_hw = (h, w)
        return sample
    resize_kwargs = resize_kwargs or {}
    hw = resize_hw((h, w), canvas=(size, size), **resize_kwargs)
    options = downsample if size < max(h, w) else upsample
    options = options or {"backend": "cv2", "interpolation": "bilinear"}
    sample.pixels = resize(sample.pixels, hw, **options)
    sample.resized_hw = tuple(hw)
    sample.pre_letterbox_hw = tuple(hw)
    return sample


def image_letterbox(sample, *, context, stride=None, auto=False, scaleup=True,
                    center=True, value=114, auto_same_shapes=False):
    if auto_same_shapes:
        auto = len({s.original_hw for s in context.samples}) == 1
    sample.pre_letterbox_hw = tuple(sample.pixels.shape[-2:] if hasattr(sample.pixels, "permute")
                                    else sample.pixels.shape[:2])
    stride = int(getattr(context.model, "stride", 32)) if stride is None else stride
    sample.pixels, sample.geometry = letterbox(
        sample.pixels, context.canvas, stride=stride, auto=auto, scaleup=scaleup,
        center=center, value=value,
    )
    sample.resized_hw = tuple(sample.geometry.resized_hw)
    return sample


def image_layout(sample, *, context, source="HWC", target="CHW"):
    sample.pixels = layout(sample.pixels, source=source, target=target)
    return sample


def image_clip(sample, *, context, minimum=0, maximum=255):
    sample.pixels = clip_pixels(sample.pixels, minimum=minimum, maximum=maximum)
    return sample


def image_pad(sample, *, context, value=0, center=False, axes=(-2, -1)):
    sample.pixels, border = pad(sample.pixels, context.canvas, value=value,
                                center=center, axes=axes)
    if sample.geometry is None:
        h, w = sample.resized_hw
        sample.geometry = Geometry(sample.original_hw, sample.resized_hw,
                                   context.canvas, border,
                                   ((sample.resized_hw[0] / sample.original_hw[0],
                                     sample.resized_hw[1] / sample.original_hw[1]),
                                    (border[0], border[1])))
    return sample


def image_rescale(sample, *, context, factor=None, divisor=None):
    sample.pixels = rescale(sample.pixels, factor, divisor=divisor)
    return sample


def image_rescale_if_max(sample, *, context, factor):
    if sample.pixels.max() <= 1:
        sample.pixels = sample.pixels * factor
    return sample


def image_normalize(sample, *, context, mean, std, axis=-1, fused_factor=None):
    sample.pixels = normalize(sample.pixels, mean, std, axis=axis,
                              fused_factor=fused_factor)
    return sample


def stack_samples(samples, *, context, backend="torch"):
    return stack([sample.pixels for sample in samples], backend=backend,
                 dtype=context.dtype, device=context.device)


def rescale_batch(values, *, context, factor=None, divisor=None):
    return rescale(values, factor, divisor=divisor)


def graph_rescale_batch(values, *, context, divisor):
    return rescale_graph_pixels(values, dtype=context.dtype, divisor=divisor)


def yolo_geometry(samples, *, context, gain="letterbox", pad="fractional",
                  round_inverse_pad=False):
    result = []
    for sample in samples:
        h, w = sample.original_hw
        geom = sample.geometry
        if geom is None:
            raise ValueError("yolo_geometry requires a geometry-producing image step")
        if gain == "pre_resize":
            scale = sample.pre_letterbox_hw[0] / h
        elif gain == "letterbox":
            scale = geom.ratio_pad[0][0]
        else:
            raise ValueError(f"unknown YOLO geometry gain: {gain}")
        if pad == "integer":
            offset = geom.pad_ltrb[:2]
        elif pad == "fractional":
            dx, dy = geom.ratio_pad[1]
            if round_inverse_pad:
                offset = (round(dx - 0.1), round(dy - 0.1))
            else:
                offset = (dx, dy)
        else:
            raise ValueError(f"unknown YOLO geometry padding: {pad}")
        result.append(((h, w), scale, offset))
    return result


def canvas_geometry(samples, *, context, single_pair=False):
    geometry = [(sample.original_hw, tuple(context.canvas)) for sample in samples]
    if single_pair:
        if len(geometry) != 1:
            raise ValueError("single_pair geometry requires exactly one image")
        return geometry[0]
    return geometry


def graph_batch(samples, *, context):
    return np.stack([sample.pixels for sample in samples])


def graph_feed(values, *, context):
    return {context.model.input_name: values}


def registered_batch(samples, *, context):
    return samples


def _bind_preprocess_steps(specs):
    from .registry import bind_operation

    return [bind_operation("preprocess", spec, inputs=("value",), runtime=("context",))
            for spec in specs]


def _apply_preprocess_steps(value, steps, context):
    for step in steps:
        value = step(value, context=context)
    return value


def build_preprocessor(config, model, device):
    """Build one type+kwargs preprocessor from canvas, image, batch and geometry ops."""
    from .registry import bind_operation

    allowed = {"canvas", "image_steps", "batch_steps", "geometry"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"preprocess unknown fields: {sorted(unknown)}")
    if not all(key in config for key in ("canvas", "image_steps", "batch_steps", "geometry")):
        raise ValueError("preprocess requires canvas, image_steps, batch_steps and geometry")
    canvas_op = bind_operation("preprocess", config["canvas"], inputs=("shapes",),
                               runtime=("model",))
    image_ops = _bind_preprocess_steps(config["image_steps"])
    batch_ops = _bind_preprocess_steps(config["batch_steps"])
    geometry_op = bind_operation("preprocess", config["geometry"], inputs=("value",),
                                 runtime=("context",))

    def prepare(images):
        shapes = [(im.height, im.width) if hasattr(im, "height")
                  else tuple(np.asarray(im).shape[:2]) for im in images]
        canvas = tuple(canvas_op(shapes, model=model))
        dtype = getattr(model, "dtype", None)
        if dtype is None:
            dtype = getattr(model, "graph_dtype", None)
        if dtype is None:
            dtype = getattr(model, "fp16", False)
            if isinstance(dtype, bool):
                if "numpy" in str(type(model)).lower():
                    dtype = np.float32
                else:
                    try:
                        import torch
                        dtype = torch.float16 if dtype else torch.float32
                    except ImportError:
                        dtype = np.float32
        if isinstance(dtype, bool):
            dtype = np.float16 if dtype else np.float32
        samples = [PreprocessSample(im, hw, hw) for im, hw in zip(images, shapes, strict=True)]
        context = PreprocessContext(canvas, model, device, dtype, tuple(samples))
        samples = [_apply_preprocess_steps(sample, image_ops, context) for sample in samples]
        values = _apply_preprocess_steps(samples, batch_ops, context)
        geometry = geometry_op(samples, context=context)
        return values, geometry

    return prepare


OPERATIONS.update({
    fn.__name__: fn for fn in (
        fixed_canvas, rect_model_canvas, autoshape_model_canvas, model_input_canvas,
        image_array, image_to_tensor, image_float, image_resize, image_resize_to_side, image_letterbox,
        image_layout, image_clip, image_pad, image_rescale, image_rescale_if_max,
        image_normalize, stack_samples, rescale_batch, graph_rescale_batch,
        yolo_geometry, canvas_geometry, graph_batch, graph_feed, registered_batch,
    )
})
