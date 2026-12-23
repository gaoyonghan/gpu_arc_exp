"""Per-image transforms. Sizes in recipes are [height, width]."""
from functools import partial
from importlib import import_module
from pathlib import Path

from src.config import load_json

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


def resize_tensor(pixels, size, mode, align_corners=None, padding_mode="reflection",
                  antialias=None, truncate_uint8=False):
    """Resize CHW floats with area pooling or an identity affine sampling grid."""
    batch = torch.from_numpy(np.ascontiguousarray(pixels))[None]
    if mode == "area":
        return F.interpolate(batch, size=size, mode=mode)[0].numpy()
    if antialias is not None or truncate_uint8:
        result = F.interpolate(batch.float(), size=size, mode=mode, align_corners=align_corners,
                               antialias=bool(antialias))
        if truncate_uint8:
            result = result.clamp(0, 255).to(torch.uint8)
        return result[0].numpy()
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


def candidate_prompts(inputs):
    """Keep label order stable: predictions refer to positions in this vocabulary."""
    labels = inputs.get('candidate_labels')
    if isinstance(labels, str):
        labels = load_json(labels)
    templates = inputs.get('templates', ['{}'])
    if not isinstance(labels, list) or not labels:
        raise ValueError('input.candidate_labels must be a non-empty list or its JSON path')
    # An empty prompt can be a valid reference. Keep its slot and tokenize it verbatim.
    groups = labels if isinstance(labels[0], list) else [[x] for x in labels]
    if not all(isinstance(g, list) and len(g) == len(groups[0]) and g and
               all(isinstance(x, str) for x in g) for g in groups):
        raise ValueError('Each class must have the same positive number of text descriptions')
    if not isinstance(templates, list) or not templates or not all(
            isinstance(t, str) and t.count('{}') == 1 for t in templates):
        raise ValueError('Every input.templates entry must have one {} placeholder')
    prompts = [t.format(label) for group in groups for label in group for t in templates]
    return prompts, len(groups[0]) * len(templates)


def hf_tokenizer(directory, *, tokenizer_class='AutoTokenizer', subfolder='', fields=None,
                 tokenizer_kwargs=None, instruction_prefix=None, suffix="", **kwargs):
    library = import_module('transformers')
    cls = getattr(library, tokenizer_class)
    if cls is not library.AutoTokenizer and not issubclass(cls, library.PreTrainedTokenizerBase):
        raise ValueError(f'Invalid tokenizer class: {tokenizer_class}')
    tokenizer = cls.from_pretrained(Path(directory) / subfolder, local_files_only=True,
                                    **(tokenizer_kwargs or {}))

    def tokenize(texts):
        content = [text + suffix for text in texts] if suffix else texts
        prompts = [instruction_prefix + text for text in content] if instruction_prefix else content
        encoded = tokenizer(prompts, return_tensors='pt', **kwargs)
        batch = {name: encoded[name] for name in (fields or encoded.keys())}
        if instruction_prefix:
            # Attend to the instruction but only pool the trailing content tokens.
            lengths = tokenizer(content, return_tensors='pt', **{**kwargs, 'add_special_tokens': False})
            lengths = lengths['attention_mask'].sum(-1, keepdim=True)
            mask = encoded['attention_mask'].bool()
            from_end = mask.flip(1).long().cumsum(1).flip(1)
            batch['pooling_mask'] = mask & (from_end <= lengths)
        return batch

    return tokenize


def sentencepiece_tokenizer(directory, *, file, max_length, pad_id, lowercase=False):
    processor = import_module('sentencepiece').SentencePieceProcessor(model_file=str(Path(directory) / file))

    def tokenize(texts):
        ids = torch.full((len(texts), max_length), pad_id, dtype=torch.long)
        for index, text in enumerate(texts):
            tokens = processor.encode(text.lower() if lowercase else text)[:max_length]
            ids[index, :len(tokens)] = torch.as_tensor(tokens)
        return {'texts': ids, 'padding_mask': ids.eq(pad_id).int()}

    return tokenize


def build_tokenizer(spec, directory):
    options = spec.get('kwargs', {})
    if spec['type'] == 'multimodal_processor':
        return multimodal_processor(directory, **options)
    if spec['type'] == 'sentencepiece':
        return sentencepiece_tokenizer(directory, **options)
    if spec['type'] == 'hf_tokenizer':
        return hf_tokenizer(directory, **options)
    library = import_module('open_clip.tokenizer')
    if spec['type'] == 'open_clip_tokenizer':
        return library.SimpleTokenizer(**options)
    if spec['type'] == 'open_clip_hf_tokenizer':
        return library.HFTokenizer(str(directory), local_files_only=True, **options)
    raise ValueError(f"Unknown tokenizer: {spec['type']}")


def multimodal_processor(directory, *, prompt=None, padding_side='right', **kwargs):
    processor = import_module('transformers').AutoProcessor.from_pretrained(directory, local_files_only=True)
    processor.tokenizer.padding_side = padding_side

    def prepare(items):
        inputs = {'text': items} if prompt is None else {'text': [prompt] * len(items), 'images': [[image] for image in items]}
        return dict(processor(**inputs, **kwargs, return_tensors='pt'))

    return prepare


def project_regions(images, regions, spatial_shapes):
    """Project one XYWH request per image to its local feature grid for ROI Align."""
    boxes = []
    for image, box, (rows, cols) in zip(images, regions, spatial_shapes.tolist(), strict=True):
        if box is None or len(box) != 4 or box[2] <= 0 or box[3] <= 0:
            raise ValueError('Expected one positive-area xywh region per sample')
        x, y, width, height = box
        boxes.append([[0, x / image.width * cols, y / image.height * rows,
                       (x + width) / image.width * cols, (y + height) / image.height * rows]])
    return torch.tensor(boxes, dtype=torch.float32)


def build_image_transform(spec, directory, inputs):
    if isinstance(spec, list):
        return build_preprocessor(spec)
    if spec['type'] == 'multimodal_processor':
        prompt = inputs.get('image_prompt')
        if not isinstance(prompt, str) or not prompt:
            raise ValueError('input.image_prompt must be a non-empty string')
        return multimodal_processor(directory, prompt=prompt, **spec.get('kwargs', {}))
    if spec['type'] == 'volume_transforms':
        tio = import_module('torchio')
        allowed = {'ToOrientation', 'Resample', 'Clamp', 'RescaleIntensity', 'CropOrPad'}
        steps = spec['steps']
        if any(op['type'] not in allowed for op in steps):
            raise ValueError('Unsupported volume transform')
        transform = tio.Compose([getattr(tio, op['type'])(**op.get('kwargs', {})) for op in steps])
        return lambda paths: torch.stack([transform(tio.ScalarImage(path)).data for path in paths])
    if spec['type'] != 'hf_image_processor':
        raise ValueError(f"Unknown image processor: {spec['type']}")
    processor = import_module('transformers').AutoImageProcessor.from_pretrained(
        directory, local_files_only=True, **spec.get('kwargs', {}))
    return lambda images: dict(processor(images=images, return_tensors='pt'))
