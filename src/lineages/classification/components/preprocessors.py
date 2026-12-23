"""Per-image transforms. Sizes in recipes are [height, width]."""
from functools import partial
from importlib import import_module

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as tv


def resize_opencv(image, size, interpolation):
    cv2 = import_module("cv2")

    modes = {'bilinear': cv2.INTER_LINEAR, 'bicubic': cv2.INTER_CUBIC, 'area': cv2.INTER_AREA}
    return cv2.resize(np.asarray(image), tuple(reversed(size)), interpolation=modes[interpolation])


def resize(image, resample, size=None, shortest_edge=None, layout=None, use_v2=False):
    if layout == 'chw':
        tv2 = import_module("torchvision.transforms.v2.functional")

        resize_fn = tv2.resize if use_v2 else tv.resize
        mode = tv.InterpolationMode(Image.Resampling(resample).name.lower())
        return resize_fn(torch.from_numpy(np.ascontiguousarray(image)), size or shortest_edge,
                             mode, antialias=True).numpy()
    if isinstance(image, np.ndarray):
        image = Image.fromarray(np.ascontiguousarray(image))
    if shortest_edge is not None:
        w, h = image.size
        size = (shortest_edge, int(w * shortest_edge / h)) if h < w else (int(h * shortest_edge / w), shortest_edge)
    return image.resize((size[1], size[0]), Image.Resampling(resample))


def batch_letterbox(images, size, stride, rect=True):
    """Stride padding is possible only when the batch has a common shape."""
    LetterBox = import_module("ultralytics.data.augment").LetterBox

    auto = rect and len({im.size for im in images}) == 1
    transform = LetterBox(new_shape=(size, size), auto=auto, stride=stride)
    return [transform(image=np.asarray(im)) for im in images]


BATCH_OPERATIONS = {"batch_letterbox": batch_letterbox}


def fit_long_edge(image, size, resample, rounding=None):
    if rounding is not None:
        quantize = {'nearest': round, 'floor': int}[rounding]
        scale = size / max(image.size)
        wh = tuple(max(1, quantize(side * scale)) for side in image.size)
        return image.resize(wh, Image.Resampling(resample))
    ratio = image.width / image.height
    wh = (size, max(1, int(size / ratio))) if ratio > 1 else (max(1, int(size * ratio)), size)
    return image.resize(wh, Image.Resampling(resample))


def pad_square(image, color, size=None):
    side = size or max(image.size)
    if side < max(image.size):
        raise ValueError("Padding canvas is smaller than the image")
    canvas = Image.new(image.mode, (side, side), tuple(color))
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def center_crop(image, size, rounding="floor", layout=None, allow_padding=True):
    if not allow_padding:
        if isinstance(image, np.ndarray):
            h, w = image.shape[-2:] if layout == 'chw' else image.shape[:2]
        else:
            w, h = image.size
        if h < size[0] or w < size[1]:
            raise ValueError(f'Crop {size} exceeds image size {[h, w]}')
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


def center_crop_aspect(image, size):
    """Crop to a target aspect ratio, truncating scaled dimensions before centering."""
    h, w = size
    scale = min(image.width / w, image.height / h)
    return center_crop(image, (int(h * scale), int(w * scale)))


def resize_tensor(pixels, size, mode, align_corners=None, padding_mode="reflection"):
    """Resize CHW floats with area pooling or an identity affine sampling grid."""
    batch = torch.from_numpy(np.ascontiguousarray(pixels))[None]
    if mode == "area":
        return F.interpolate(batch, size=size, mode=mode)[0].numpy()
    theta = torch.eye(2, 3, dtype=batch.dtype)[None]
    grid = F.affine_grid(theta, (*batch.shape[:2], *size), align_corners=align_corners)
    return F.grid_sample(batch, grid, mode=mode, padding_mode=padding_mode,
                         align_corners=align_corners)[0].numpy()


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
    "center_crop_aspect": center_crop_aspect, "resize_tensor": resize_tensor,
    "contiguous": np.ascontiguousarray,
    "fit_long_edge": fit_long_edge, "pad_square": pad_square,
    "resize_opencv": resize_opencv, "resize": resize, "center_crop": center_crop, "relative_center_crop": relative_center_crop,
    "conditional_crop_resize": conditional_crop_resize, "rescale": rescale, "normalize": normalize,
    "rescale_normalize_fused": fused_normalize, "to_chw": to_chw,
    "ensure_rgb": lambda im: im.convert("RGB"), "convert_gray": lambda im: im.convert("L"),
    "cast_float": lambda x: np.asarray(x, dtype=np.float32),
    "affine_pixels": lambda x, divisor, offset: np.asarray(x, dtype=np.float32) / divisor + offset,
    "reverse_channels": lambda x, axis: np.flip(x, axis), "transpose_hw": lambda x: np.swapaxes(x, -2, -1),
}


def build_preprocessor(steps):
    batch_transform = None
    if steps and steps[0]['type'] in BATCH_OPERATIONS:
        first, *steps = steps
        if first.get('enabled', True):
            batch_transform = partial(BATCH_OPERATIONS[first['type']], **first.get('kwargs', {}))
    operations = [partial(OPERATIONS[s['type']], **s.get('kwargs', {})) for s in steps if s.get('enabled', True)]

    def prepare(images):
        if batch_transform is not None:
            images = batch_transform(images)
        batch = []
        for image in images:
            pixels = image
            for operation in operations:
                pixels = operation(pixels)
            batch.append(pixels)
        return torch.from_numpy(np.stack(batch))

    return prepare
