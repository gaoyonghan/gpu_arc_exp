"""Configuration-selected image and prompt preparation operations."""
from dataclasses import dataclass, field
from importlib import import_module
from ..contracts import bind
import re

import numpy as np


@dataclass
class PreparedBatch:
    inputs: object
    geometry: list
    auxiliary: list
    context: dict = field(default_factory=dict)


def _tensor(value):
    torch = import_module("torch")

    if isinstance(value, dict):
        return {key: _tensor(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_tensor(item) for item in value)
    if isinstance(value, list):
        return [_tensor(item) for item in value]
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value))
    return value


def _move(value, runtime):
    if isinstance(value, dict):
        return {key: _move(item, runtime) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move(item, runtime) for item in value)
    if isinstance(value, list):
        return [_move(item, runtime) for item in value]
    if hasattr(value, "to"):
        return runtime.move_batch(value)
    return value


def _ensure_rgb(state):
    state["images"] = [image if image.mode == "RGB" else image.convert("RGB") for image in state["images"]]
    return state


def _resize_shortest_edge(state, size, max_size=None, resample=2, size_divisor=1):
    Image = import_module("PIL.Image")

    resized = []
    for image, geometry in zip(state["images"], state["geometry"], strict=True):
        width, height = image.size
        short, long = sorted((width, height))
        target = min(size, max_size * short / long) if max_size else size
        out_short, out_long = round(target), int(target * long / short)
        out_w, out_h = (out_short, out_long) if width < height else (out_long, out_short)
        out_w -= out_w % size_divisor
        out_h -= out_h % size_divisor
        resized.append(image.resize((out_w, out_h), Image.Resampling(resample)))
        geometry["scale"] = [out_w / width, out_h / height]
        geometry["resized_hw"] = [out_h, out_w]
        geometry["input_hw"] = [out_h, out_w]
    state["images"] = resized
    return state


def _resize_fixed(state, width, height, keep_ratio=False, resample=2, rounding='nearest'):
    Image = import_module("PIL.Image")

    result = []
    for image, geometry in zip(state["images"], state["geometry"], strict=True):
        old_w, old_h = image.size
        if keep_ratio:
            scale = min(width / old_w, height / old_h)
            if rounding == 'floor_2dp':
                Decimal = import_module("decimal").Decimal
                ROUND_HALF_UP = import_module("decimal").ROUND_HALF_UP

                def quantize(value):
                    return int(Decimal.from_float(value).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
            elif rounding == 'nearest':
                quantize = round
            else:
                raise ValueError(f'Unsupported resize rounding: {rounding}')
            new_w, new_h = max(1, quantize(old_w * scale)), max(1, quantize(old_h * scale))
        else:
            new_w, new_h = width, height
        result.append(image.resize((new_w, new_h), Image.Resampling(resample)))
        geometry["scale"] = [new_w / old_w, new_h / old_h]
        geometry["resized_hw"] = [new_h, new_w]
        geometry["input_hw"] = [new_h, new_w]
    state["images"] = result
    return state


def _batch_canvas(images, width, height, stride, pad):
    """Fit an aspect-preserving batch, then round the canvas up in stride units."""
    sizes = np.array([image.size for image in images], dtype=np.float64)
    scales = np.min(np.array([width, height]) / sizes, axis=1, keepdims=True)
    extent = np.max(sizes * scales, axis=0)
    return tuple(int(n) for n in np.ceil(extent / stride + pad) * stride)


def _letterbox(state, width, height, color=(114, 114, 114), auto_stride=None, rounding='nearest',
               downsample_area=False, realized_scale=False, batch_stride=None, stride_pad=0):
    cv2 = import_module("cv2")

    if batch_stride is not None and auto_stride is not None:
        raise ValueError("batch_stride and auto_stride are mutually exclusive")
    if stride_pad < 0 or (stride_pad and not batch_stride):
        raise ValueError("stride_pad requires a positive batch_stride and nonnegative padding")
    canvas_w, canvas_h = width, height
    if batch_stride is not None:
        if batch_stride <= 0:
            raise ValueError("batch_stride must be positive")
        canvas_w, canvas_h = _batch_canvas(state['images'], width, height, batch_stride, stride_pad)
    result = []
    for image, geometry in zip(state['images'], state['geometry'], strict=True):
        old_w, old_h = image.size
        scale = min(width / old_w, height / old_h)
        quantize = {'nearest': round, 'floor': int, 'ceil': np.ceil}[rounding]
        w, h = min(width, int(quantize(old_w * scale))), min(height, int(quantize(old_h * scale)))
        interpolation = cv2.INTER_AREA if downsample_area and scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(np.asarray(image), (w, h), interpolation=interpolation)
        dw, dh = canvas_w - w, canvas_h - h
        if auto_stride is not None:
            dw, dh = dw % auto_stride, dh % auto_stride
        left, top = dw // 2, dh // 2
        right, bottom = dw - left, dh - top
        result.append(cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color))
        ratios = (w / old_w, h / old_h) if realized_scale else (scale, scale)
        geometry.update(scale=ratios, padding_ltrb=(left, top, right, bottom),
                        resized_hw=(h, w), input_hw=(h + dh, w + dw))
    state['images'] = result
    return state


def _to_array(state, dtype="float32"):
    state["pixels"] = [np.asarray(image, dtype=dtype) for image in state.pop("images")]
    return state


def _rescale(state, factor=1., dtype='float32', divisor=None):
    if divisor is not None and (not divisor or factor != 1):
        raise ValueError('Use a nonzero divisor or a multiplier, not both')
    arrays = [np.asarray(pixels, dtype=dtype) for pixels in state['pixels']]
    state['pixels'] = [p * factor if divisor is None else p / divisor for p in arrays]
    return state


def _normalize(state, mean, std, axis=-1):
    mean = np.asarray(mean, np.float32)
    std = np.asarray(std, np.float32)
    for index, pixels in enumerate(state["pixels"]):
        shape = [1] * pixels.ndim
        shape[axis] = len(mean)
        state["pixels"][index] = (pixels.astype(np.float32) - mean.reshape(shape)) / std.reshape(shape)
    return state


def _srgb_to_linear(state):
    state['pixels'] = [np.where(p <= .04045, p / 12.92, ((p + .055) / 1.055) ** 2.4)
                       for p in state['pixels']]


def _gamma_encode(state, gain, exponent, offset, cutoff, slope):
    state['pixels'] = [np.where(p > cutoff, gain * (np.abs(p) ** exponent - offset), slope * p)
                       for p in state['pixels']]


def _sample_square(state, side):
    """Sample a square texture at grid corners, using half-pixel bilinear coordinates."""
    for i, (pixels, geometry) in enumerate(zip(state['pixels'], state['geometry'], strict=True)):
        h, w = pixels.shape[:2]
        size = max(h, w)
        step = np.float32(size / side)
        grid = np.arange(side, dtype=np.float32) * step
        x, y = grid + (w - size) / 2, grid + (h - size) / 2
        valid = ((y[:, None] >= 0) & (y[:, None] <= h) & (x >= 0) & (x <= w))
        x, y = np.clip(x - .5, 0, w - 1), np.clip(y - .5, 0, h - 1)
        x0, y0 = x.astype(int), y.astype(int)
        x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
        dx, dy = (x % 1)[None, :, None], (y % 1)[:, None, None]
        upper = pixels[y0[:, None], x0] * (1 - dx) + pixels[y0[:, None], x1] * dx
        lower = pixels[y1[:, None], x0] * (1 - dx) + pixels[y1[:, None], x1] * dx
        state['pixels'][i] = (upper * (1 - dy) + lower * dy) * valid[..., None]
        px, py = (size - w) / (2 * step), (size - h) / (2 * step)
        geometry.update(scale=(1 / step, 1 / step), padding_ltrb=(px, py, px, py), input_hw=(side, side))


def _layout(state, layout="CHW", dtype="float32"):
    if layout not in ("CHW", "HWC"):
        raise ValueError(f"Unsupported image layout {layout}")
    state["pixels"] = [np.moveaxis(np.asarray(p, dtype=dtype), -1, 0)
                       if layout == "CHW" else np.asarray(p, dtype=dtype)
                       for p in state["pixels"]]
    return state


def _resize_bilinear_chw(pixels, height, width):
    """Bilinear resize matching interpolate(align_corners=False, antialias=False)."""
    _, source_h, source_w = pixels.shape
    y = (np.arange(height, dtype=np.float64) + 0.5) * source_h / height - 0.5
    x = (np.arange(width, dtype=np.float64) + 0.5) * source_w / width - 0.5
    y = np.clip(y, 0, source_h - 1)
    x = np.clip(x, 0, source_w - 1)
    y0, x0 = np.floor(y).astype(np.intp), np.floor(x).astype(np.intp)
    y1, x1 = np.minimum(y0 + 1, source_h - 1), np.minimum(x0 + 1, source_w - 1)
    wy = np.asarray(y - y0, dtype=pixels.dtype)[None, :, None]
    wx = np.asarray(x - x0, dtype=pixels.dtype)[None, None, :]
    top = pixels[:, y0[:, None], x0[None, :]] * (1 - wx) + pixels[:, y0[:, None], x1[None, :]] * wx
    bottom = pixels[:, y1[:, None], x0[None, :]] * (1 - wx) + pixels[:, y1[:, None], x1[None, :]] * wx
    return top * (1 - wy) + bottom * wy


def _resize_chw(state, height, width, keep_ratio=False, antialias=False, inverse_ratio=False):
    try:
        F = import_module("torch.nn.functional")
    except (ImportError, ModuleNotFoundError) as exc:
        if antialias:
            raise RuntimeError("resize_chw with antialias=True requires torch.nn.functional") from exc
        F = None

    for i, (pixels, geometry) in enumerate(zip(state['pixels'], state['geometry'], strict=True)):
        h, w = pixels.shape[-2:]
        if keep_ratio:
            scale = min(height / h, width / w)
            if inverse_ratio:
                # Scenic floors dimensions after division by the inverse scale.
                ratio = max(h / height, w / width)
                size = min(height, max(1, int(h / ratio))), min(width, max(1, int(w / ratio)))
            else:
                size = max(1, int(h * scale)), max(1, int(w * scale))
            geometry['scale'] = (scale, scale)
        else:
            size = height, width
            geometry['scale'] = (width / w, height / h)
        if F is None:
            state['pixels'][i] = _resize_bilinear_chw(pixels, *size)
        else:
            state['pixels'][i] = F.interpolate(_tensor(pixels)[None], size=size, mode='bilinear',
                                               align_corners=False, antialias=antialias)[0].numpy()
        geometry.update(resized_hw=size, input_hw=size)
    return state


def _pad_canvas(state, height, width, value=0, center=False):
    for i, (pixels, geometry) in enumerate(zip(state['pixels'], state['geometry'], strict=True)):
        h, w = pixels.shape[-2:]
        dw, dh = width - w, height - h
        left, top = (dw // 2, dh // 2) if center else (0, 0)
        state['pixels'][i] = np.pad(pixels, ((0, 0), (top, dh - top), (left, dw - left)),
                                    constant_values=value)
        geometry.update(padding_ltrb=(left, top, dw - left, dh - top), input_hw=(height, width))
    return state


def _constant_mask(state, height, width, value=1):
    state['pixel_masks'] = [np.full((height, width), value, dtype=np.int64) for _ in state['pixels']]
    return state


def _batch_pad(state, value=0):
    pixels = state["pixels"]
    max_h = max(item.shape[-2] for item in pixels)
    max_w = max(item.shape[-1] for item in pixels)
    padded, masks = [], []
    for item, geometry in zip(pixels, state["geometry"], strict=True):
        height, width = item.shape[-2:]
        canvas = np.full((item.shape[0], max_h, max_w), value, dtype=item.dtype)
        canvas[:, :height, :width] = item
        mask = np.zeros((max_h, max_w), dtype=np.int64)
        mask[:height, :width] = 1
        padded.append(canvas)
        masks.append(mask)
        geometry["batch_hw"] = [max_h, max_w]
    state["pixels"] = padded
    state["pixel_masks"] = masks
    return state


def _stack(state, field="pixel_values", mask_field=None, as_tensor=True):
    convert = _tensor if as_tensor else np.asarray
    state["inputs"] = {field: convert(np.stack(state.pop("pixels")))}
    if mask_field:
        state["inputs"][mask_field] = convert(np.stack(state.pop("pixel_masks")))
    return state


def _region_messages(state, template='{prompt}', max_regions=100):
    messages = []
    for sample in state['samples']:
        meta = sample.metadata
        boxes, scores = meta['bbox_list'], meta['score_list']
        if len(boxes) != len(scores) or not 0 < len(boxes) <= max_regions:
            raise ValueError(f'Invalid region proposals for {sample.sample_id}')
        prompt = state['input'].get('prompt') or meta.get('prompt')
        if not prompt:
            prompt = meta['conversations'][0]['value']
        messages.append([{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': str(sample.path)}},
            {'type': 'text', 'text': template.format(prompt=prompt)},
        ], 'bbox_list': [list(box) for box in boxes]}])
    state['messages'] = messages
    return state


def _encode_regions(state, chat_format):
    prepare_inputs = import_module("vlm_fo1.mm_utils").prepare_inputs

    bundle = state['bundle']
    state['inputs'] = []
    for conversation in state['messages']:
        inputs = prepare_inputs(chat_format, bundle.model, bundle.assets['processors'],
                                bundle.assets['tokenizer'], conversation, device=str(state['runtime'].device))
        for key in ('streamer', 'top_p', 'temperature', 'do_sample', 'max_new_tokens'):
            inputs.pop(key, None)
        state['inputs'].append(inputs)
    return state


def _camera_image(state):
    preprocess = import_module("wilddet3d.preprocessing").preprocess

    (sample,) = state['samples']
    def array(key):
        value = sample.metadata.get(key)
        if isinstance(value, str):
            return np.load(value, allow_pickle=False)
        return None if value is None else np.asarray(value, dtype=np.float32)

    data = preprocess(np.asarray(sample.image), intrinsics=array('intrinsics'), depth=array('depth'))
    left, right, top, bottom = data['padding']
    h, w = data['input_hw']
    ow, oh = sample.image.size
    state['geometry'][0].update(input_hw=(h, w), padding_ltrb=(left, top, right, bottom),
                                scale=((w - left - right) / ow, (h - top - bottom) / oh))
    state['camera'] = data
    return state


def _text_camera_batch(state):
    torch = import_module("torch")
    WildDet3DInput = import_module("wilddet3d.data_types").WildDet3DInput

    data, runtime = state['camera'], state['runtime']
    texts = state['input']['texts']
    if not isinstance(texts, list) or not texts:
        raise ValueError('input.texts must be a non-empty list')
    batch = WildDet3DInput(
        images=runtime.move_batch(data['images']), intrinsics=runtime.move_batch(data['intrinsics'][None]),
        img_ids=torch.zeros(len(texts), device=runtime.device, dtype=torch.long),
        text_ids=torch.arange(len(texts), device=runtime.device), unique_texts=texts,
        padding=[data['padding']],
    )
    if 'depth_gt' in data:
        batch.depth_gt = runtime.move_batch(data['depth_gt'])
    state['inputs'] = batch
    return state


def _names(state):
    names = state['input'].get('texts')
    if not isinstance(names, list) or not names or not all(isinstance(s, str) and s.strip() for s in names):
        raise ValueError('input.texts must contain nonempty category names in evaluation order')
    return names


def _words(name):
    return name.lower().replace('_', ' ').replace('(', ' ').replace(')', ' ').split()


def caption_tokens(state):
    torch = import_module('torch')
    tokenizer = state['bundle'].assets['tokenizer']
    caption, spans = '', []
    for name in _names(state):
        intervals = []
        for word in _words(name):
            if caption:
                caption += ' '
            start = len(caption)
            caption += word
            intervals.append((start, len(caption)))
        caption += ' .'
        spans.append(intervals)
    tokens = tokenizer([caption] * len(state['samples']), return_tensors='pt', return_offsets_mapping=True,
                       return_token_type_ids=True)
    offsets = tokens.pop('offset_mapping')[0].tolist()
    model = state['bundle'].model
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    width = model.config.max_text_len
    if len(offsets) > width:
        raise ValueError(f'Caption length {len(offsets)} exceeds {width} tokens')
    weights = torch.zeros(len(spans), width)
    for c, intervals in enumerate(spans):
        for i, (lo, hi) in enumerate(offsets):
            if hi > lo and any(lo < end and hi > start for start, end in intervals):
                weights[c, i] = 1
    counts = weights.sum(dim=1, keepdim=True)
    if (counts == 0).any():
        raise ValueError('A category has no tokens in the caption')
    state['inputs'].update(tokens)
    state['context']['category_projection'] = weights / counts


def task_class_tokens(state, max_length):
    torch = import_module('torch')
    tokenizer = state['bundle'].assets['tokenizer']
    names = [' '.join(_words(n)) for n in _names(state)]
    count = len(state['samples'])
    for prefix, texts in [('tasks', ['Detect ' + ', '.join(names) + '.'] * count), ('classes', names * count)]:
        encoded = tokenizer(texts, return_tensors='pt', return_token_type_ids=False, max_length=max_length,
                            padding='max_length', truncation=True)
        state['inputs'].update({f'{prefix}_{key}': value for key, value in encoded.items()})
    state['inputs']['classes_structure'] = torch.full((count,), len(names), dtype=torch.long)


def _canonical(prompt):
    return re.sub('-+', '-', ' '.join(re.sub('[^a-z0-9- ]', ' ', prompt.lower()).split())).strip()


def template_embeddings(state, backbone, templates, chunk_size, max_length):
    torch = import_module('torch')
    bundle = state['bundle']
    names = _names(state)
    if not templates or chunk_size < 1 or max_length < 1:
        raise ValueError('Template encoding requires templates, a positive chunk size and token length')
    key = (backbone, tuple(names), tuple(templates), chunk_size, max_length)
    if bundle.assets.get('template_key') != key:
        model = bundle.model.module if isinstance(bundle.model, torch.nn.DataParallel) else bundle.model
        encoder, tokenizer = getattr(model, backbone), bundle.assets['tokenizer']
        queries = []
        for template in templates:
            prompts = [_canonical(template.format(n)) for n in names]
            chunks = []
            for start in range(0, len(prompts), chunk_size):
                tokens = tokenizer(prompts[start:start + chunk_size], padding='max_length', max_length=max_length,
                                   truncation=True, return_tensors='pt').to(state['runtime'].device)
                values = encoder.get_text_features(**tokens)
                chunks.append(values if torch.is_tensor(values) else values.pooler_output)
            queries.append(torch.cat(chunks))
        bundle.assets.update(template_key=key, template_queries=queries)
    state['inputs']['template_queries'] = bundle.assets['template_queries']


OPERATIONS = {
    'ensure_rgb': _ensure_rgb, 'resize_shortest_edge': _resize_shortest_edge,
    'resize_fixed': _resize_fixed, 'letterbox': _letterbox, 'to_array': _to_array,
    'rescale': _rescale, 'normalize': _normalize, 'layout': _layout,
    'constant_mask': _constant_mask, 'resize_chw': _resize_chw, 'pad_canvas': _pad_canvas,
    'srgb_to_linear': _srgb_to_linear, 'sample_square': _sample_square, 'gamma_encode': _gamma_encode,
    'batch_pad': _batch_pad, 'stack': _stack, 'region_messages': _region_messages,
    'encode_regions': _encode_regions, 'camera_image': _camera_image,
    'text_camera_batch': _text_camera_batch, 'caption_tokens': caption_tokens,
    'task_class_tokens': task_class_tokens, 'template_embeddings': template_embeddings,
}


def build_preprocessor(steps, runtime):
    operations = [bind(OPERATIONS, step, None) for step in steps]

    def prepare(samples, bundle, input_config):
        geometry = [{'original_hw': (s.image.height, s.image.width)} for s in samples]
        state = dict(samples=samples, bundle=bundle, input=input_config, runtime=runtime,
                     geometry=geometry, context={}, images=[s.image for s in samples])
        for operation in operations:
            operation(state)
        return PreparedBatch(_move(state['inputs'], runtime), geometry, [s.metadata for s in samples], state['context'])

    return prepare
