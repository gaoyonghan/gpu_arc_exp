"""Decode model outputs independently of the network loader."""

import json
import math
import os
from contextlib import ExitStack, contextmanager
from fcntl import LOCK_EX, LOCK_SH, flock
from pathlib import Path
from shutil import rmtree

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.nn.functional import interpolate
from torchvision.ops import box_convert
from torchvision.ops import nms as suppress
from transformers.models.mask2former.image_processing_mask2former import (
    compute_segments,
    remove_low_and_no_objects,
)

from ..contracts import bind, operations
from .preprocessors import (
    as_array,
    convert_dtype,
    crop,
    normalize,
    reshape,
    resize,
    transpose,
)


def select_output(output, field=None, indices=(), allow_tensor=False):
    if field and not (allow_tensor and hasattr(output, "shape")):
        output = output[field] if isinstance(output, dict) else getattr(output, field)
    for i in indices:
        output = output[i]
    return output


def activation(value, method="sigmoid", axis=-1):
    if hasattr(value, "detach"):
        if method == "sigmoid":
            return value.float().sigmoid()
        if method == "softmax":
            return value.float().softmax(axis)
    data = np.asarray(value, dtype=np.float32)
    if method == "sigmoid":
        return 1 / (1 + np.exp(-np.clip(data, -80, 80)))
    if method == "softmax":
        exp = np.exp(data - data.max(axis=axis, keepdims=True))
        return exp / exp.sum(axis=axis, keepdims=True)
    raise ValueError(method)


def quantize(value, rounding="floor", scale=255):
    data = np.clip(as_array(value) * scale, 0, scale)
    if not np.isfinite(data).all():
        raise ValueError("Invalid mask values")
    return {"round": np.rint, "floor": np.floor}[rounding](data).astype(
        np.uint8 if scale <= 255 else np.uint16
    )


def gaussian_blur(value, radius):
    return Image.fromarray(as_array(value)).filter(ImageFilter.GaussianBlur(radius))


def to_mask(
    value,
    method="threshold",
    axis=1,
    threshold=0.5,
    operator=">=",
    include_alpha=False,
    context=None,
):
    if method == "argmax":
        if hasattr(value, "detach"):
            return value.argmax(dim=axis)
        return np.asarray(value).argmax(axis=axis)
    if method != "threshold":
        raise ValueError(method)
    if isinstance(value, dict):
        context.extras.update(value)
        value = value["alpha"]
    alpha = as_array(value)
    if not np.isfinite(alpha).all():
        raise ValueError("Non-finite foreground prediction")
    if include_alpha:
        context.extras["alpha"] = alpha
    return {">": np.greater, ">=": np.greater_equal}[operator](alpha, threshold).astype(
        np.uint8
    )


def map_labels(value, label_map):
    if isinstance(value, dict):
        labels = [label_map[str(int(label))] for label in value["labels"]]
        return dict(value, labels=labels)
    return np.asarray(label_map)[as_array(value)]


def select_candidates(
    value, *, method, context, num_classes=None, threshold=0.0, confidence_threshold=0.0
):
    if method == "best":
        masks = []
        for scores, items in value:
            if items is not None and len(items) and scores.max() > confidence_threshold:
                masks.append(as_array(items[scores.argmax()]).reshape(context.size))
        return {"masks": np.asarray(masks, dtype=bool).reshape(-1, *context.size)}
    if method != "boxes":
        raise ValueError(method)

    detection, prototypes = value
    rows = detection[0].T
    scores, labels = rows[:, 4 : 4 + num_classes].max(dim=1)
    keep = scores > threshold
    return {
        "boxes": box_convert(rows[keep, :4], "cxcywh", "xyxy"),
        "scores": scores[keep],
        "labels": labels[keep],
        "coefficients": rows[keep, 4 + num_classes :],
        "prototypes": prototypes[0],
    }


def nms(value, *, iou, max_det, class_agnostic=False):
    boxes = value["boxes"]
    if not class_agnostic:
        boxes = boxes + value["labels"][:, None] * 7680
    keep = suppress(boxes, value["scores"], iou)[:max_det]
    return {k: v if k == "prototypes" else v[keep] for k, v in value.items()}


def _prototypes(value, context, retina):
    h, w = context.size
    ph, pw = context.geometry["padded"]
    boxes = value["boxes"]
    if not len(boxes):
        return {"labels": [], "masks": np.empty((0, h, w), bool)}
    if retina:
        top, left, _, _ = context.geometry["crop"]
        boxes = (boxes - boxes.new_tensor([left, top, left, top])) / context.geometry[
            "gain"
        ]
    prototypes = value["prototypes"].float()
    logits = (value["coefficients"] @ prototypes.flatten(1)).reshape(
        -1, *prototypes.shape[-2:]
    )

    def restore(masks):
        mh, mw = masks.shape[-2:]
        ratio = min(mh / h, mw / w)
        rh, rw = round(ratio * h), round(ratio * w)
        y, x = (mh - rh) // 2, (mw - rw) // 2
        return interpolate(
            masks[..., y : y + rh, x : x + rw].float(),
            (h, w),
            mode="bilinear",
            align_corners=False,
        )

    def decode(chunk, regions):
        scaled = (
            restore(chunk)
            if retina
            else interpolate(chunk, (ph, pw), mode="bilinear", align_corners=False)
        )
        mask = scaled > 0
        x1, y1, x2, y2 = regions.T[:, :, None, None]
        x = torch.arange(mask.shape[-1], device=mask.device)
        y = torch.arange(mask.shape[-2], device=mask.device)[:, None]
        mask &= (x >= x1) & (x < x2)
        mask &= (y >= y1) & (y < y2)
        return (mask if retina else restore(mask) > 0.5)[0].cpu().numpy()

    step = max(1, 16000000 // max(h * w, ph * pw))
    masks = [
        decode(logits[None, i : i + step], boxes[i : i + step])
        for i in range(0, len(boxes), step)
    ]
    return {"masks": np.concatenate(masks), "labels": value["labels"].tolist()}


def _queries(output, context, crop_padding=True):
    pixels = context.inputs["pixel_values"]
    masks = interpolate(
        output.masks_queries_logits.float(),
        size=pixels.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    scores = torch.einsum(
        "bqc,bqhw->bchw",
        output.class_queries_logits.float().softmax(-1)[..., :-1],
        masks.sigmoid(),
    )
    if crop_padding and "pixel_mask" in context.inputs:
        valid = context.inputs["pixel_mask"][0].bool()
        scores = scores[
            ..., : int(valid.any(dim=1).sum()), : int(valid.any(dim=0).sum())
        ]
    return scores


def compute_panoptic(outputs, size, options, stuff):
    class_logits = outputs.class_queries_logits[0].float()
    probabilities = interpolate(
        outputs.masks_queries_logits.float(),
        size=size,
        mode="bilinear",
        align_corners=False,
    )[0].sigmoid()
    scores, labels = class_logits.softmax(-1).max(-1)
    probabilities, scores, labels = remove_low_and_no_objects(
        probabilities, scores, labels, options["threshold"], class_logits.shape[-1] - 1
    )
    if not len(probabilities):
        return {"segmentation": torch.full(size, -1), "segments_info": []}
    partitions, segments = compute_segments(
        mask_probs=probabilities,
        pred_scores=scores,
        pred_labels=labels,
        mask_threshold=options["mask_threshold"],
        overlap_mask_area_threshold=options["overlap_mask_area_threshold"],
        label_ids_to_fuse=stuff,
        target_size=None,
    )
    return {"segmentation": partitions, "segments_info": segments}


def decode_masks(
    output, *, context, method, category_map=None, thing_ids=(), **options
):
    size = context.size
    processor = context.processor
    if method == "prototypes":
        return _prototypes(output, context, **options)
    if method == "queries":
        return _queries(output, context, **options)
    if method == "prompt":
        inputs = context.inputs
        masks = processor.image_processor.post_process_masks(
            output.pred_masks.cpu(),
            inputs["original_sizes"],
            inputs["reshaped_input_sizes"],
            **options,
        )[0]
        return {"masks": masks[:, 0].numpy()}
    if method == "processor_semantic":
        return processor.post_process_semantic_segmentation(
            output, target_sizes=[size], **options
        )[0]
    if method == "rf_detr_instances":
        result = processor.post_process_instance_segmentation(
            output, target_sizes=[size], return_binary_maps=True, **options
        )[0]
        ids = [item["label_id"] for item in result["segments_info"]]
        masks = as_array(result["segmentation"]) if ids else np.empty((0, *size), bool)
        return {"labels": ids, "masks": masks}
    mapping = {int(k): v for k, v in category_map.items()}
    if method == "universal_instances":
        probs = output.class_queries_logits[0].float().softmax(-1)[:, :-1]
        indices = probs.flatten().topk(len(probs), sorted=False).indices
        labels = [mapping[label] for label in (indices % probs.shape[1]).tolist()]
        planes = interpolate(
            output.masks_queries_logits.float(),
            size=size,
            mode="bilinear",
            align_corners=False,
        )
        return {
            "masks": as_array(planes[0, indices // probs.shape[1]] > 0),
            "labels": labels,
        }
    stuff = {key for key, category in mapping.items() if category not in thing_ids}
    if method == "universal_panoptic":
        raw = compute_panoptic(output, size, options, stuff)
    elif method in ("eomt_panoptic", "detr_panoptic"):
        if method == "eomt_panoptic":
            options["stuff_classes"] = sorted(stuff)
        raw = processor.post_process_panoptic_segmentation(
            output, target_sizes=[size], **options
        )[0]
    else:
        raise ValueError(method)
    partitions = as_array(raw["segmentation"])
    mask = np.full(size, 255, dtype=np.int64)
    for segment in raw["segments_info"]:
        label = int(segment["label_id"])
        if label in mapping:
            mask[partitions == segment["id"]] = mapping[label]
    return mask


def merge_masks(value, mode="union", classes=None, context=None, logit_threshold=0.0):
    if mode == "frames":
        frames = np.zeros(context.size, np.uint8)
        for i, (ids, logits) in value.items():
            if tuple(logits.shape) != (len(ids), 1, *context.size[1:]):
                raise ValueError("Invalid video mask shape")
            for j in sorted(range(len(ids)), key=ids.__getitem__, reverse=True):
                frames[i][as_array(logits[j, 0]) > logit_threshold] = ids[j]
        return frames
    masks = as_array(value["masks"])
    if mode == "union":
        return masks.any(axis=0).astype(np.uint8)
    if mode != "by_class":
        raise ValueError(mode)
    if context is not None:
        context.extras.update(axes="CYX", class_ids=classes)
    positions = {label: i for i, label in enumerate(classes)}
    result = np.zeros((len(classes), *masks.shape[-2:]), np.uint8)
    for label, mask in zip(value["labels"], masks, strict=True):
        if label in positions:
            result[positions[label]] |= mask.astype(bool)
    return result


def restore_volume(logits, *, context, foreground_channel, logit_threshold):
    data = context.geometry["transformed"]
    data["pred"] = (logits[0] > logit_threshold).to(torch.uint8).cpu()
    restored = context.geometry["restore"](data)["pred"][foreground_channel]
    return as_array(restored).transpose(2, 1, 0).astype(np.uint8, copy=False)


def compute_scores(output, alpha):
    logits, attentions, size, reference_mean, reference_deviation = output
    probability = (
        interpolate(logits, size=size, mode="bilinear", align_corners=False)
        .sigmoid()[0, 0]
        .float()
        .cpu()
        .numpy()
    )
    mean_attention = torch.stack(
        [layer.mean(dim=1)[:, 0, 1:] for layer in attentions]
    ).mean(dim=0)
    attention_mean = float(mean_attention.float().mean().item())
    feature_score = math.exp(
        -abs(attention_mean - reference_mean) / (reference_deviation + 1e-8)
    )
    pixel_score = 1.0 - float(probability.mean())
    combined_score = alpha * feature_score + (1.0 - alpha) * pixel_score
    return {
        "alpha": probability,
        "scores": {"s_f": feature_score, "s_p": pixel_score, "s_h": combined_score},
    }


OPERATIONS = {
    fn.__name__: fn
    for fn in (
        select_output,
        reshape,
        transpose,
        convert_dtype,
        activation,
        normalize,
        quantize,
        resize,
        crop,
        gaussian_blur,
        to_mask,
        map_labels,
        select_candidates,
        nms,
        decode_masks,
        merge_masks,
        restore_volume,
        compute_scores,
    )
}


def build_postprocessor(steps):
    chain = [bind(fn, kw) for fn, kw in operations(steps, OPERATIONS)]

    def postprocess(value, context):
        if context.empty:
            return np.zeros(context.size, np.uint8)
        for transform in chain:
            value = transform(value, context)
        result = as_array(value)
        if (
            result.ndim == len(context.size) + 1
            and result.shape[0] == 1
            and "axes" not in context.extras
        ):
            result = result[0]
        return result

    return postprocess


def read_mask(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        data = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".png":
        with Image.open(path) as image:
            data = np.asarray(image)
        if data.ndim != 2:
            raise ValueError(f"Expected a single-channel PNG: {path}")
    else:
        raise ValueError(f"Unsupported mask format: {path}")
    if (
        data.ndim not in (2, 3)
        or not data.size
        or data.dtype.kind not in "biuf"
        or not np.isfinite(data).all()
    ):
        raise ValueError(f"Invalid mask: {path}")
    return data


def read_mask_manifest(path, field):
    path = Path(path)
    index = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            identifier = record["sample_id"]
            if not identifier or identifier in index:
                raise ValueError(
                    f"Empty or duplicate sample ID in {path}: {identifier!r}"
                )
            index[identifier] = record[field]
    return index


def save_mask(array, path):
    """Use a lossless grayscale PNG when possible. Never truncate IDs or quantize floats."""
    data = np.asarray(array)
    if (
        data.ndim < 2
        or not data.size
        or data.dtype.kind not in "biuf"
        or not np.isfinite(data).all()
    ):
        raise ValueError(
            "Mask must be a finite, nonempty numeric array with at least two axes"
        )
    png = (
        data.ndim == 2
        and data.dtype.kind in "biu"
        and data.min() >= 0
        and data.max() <= 65535
    )
    target = Path(str(path) + (".png" if png else ".npy"))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        if png:
            dtype = np.uint8 if data.max() <= 255 else np.uint16
            Image.fromarray(data.astype(dtype, copy=False)).save(stream, format="PNG")
        else:
            np.save(stream, data, allow_pickle=False)
    return target


@contextmanager
def lock_mask_directories(*manifests, exclusive=False):
    """Keep mask paths stable while indexes are being read or replaced."""
    parents = {Path(manifest).parent.resolve() for manifest in manifests}
    with ExitStack() as stack:
        for parent in sorted(parents):
            descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
            stack.callback(os.close, descriptor)
            flock(descriptor, LOCK_EX if exclusive else LOCK_SH)
        yield


@contextmanager
def _stage_masks(output, mask_root):
    staging = output.with_name(f".{output.name}.staging")
    index = staging / "index.jsonl"
    staged_masks = staging / mask_root
    published = output.parent / mask_root
    previous = staging / "previous"

    def clear_staging():
        # The staged index disappears once it has been published.
        if index.exists():
            if not staged_masks.exists() and published.exists():
                published.rename(staged_masks)
            if previous.exists():
                previous.rename(published)
        rmtree(staging)

    with lock_mask_directories(output, exclusive=True):
        if staging.exists():
            clear_staging()
        staged_masks.mkdir(parents=True)
        try:
            yield staging, index
            if published.exists():
                published.rename(previous)
            staged_masks.rename(published)
            index.replace(output)
        finally:
            clear_staging()


def write_mask_manifest(rows, output, field="predictions", mask_dir=None, **metadata):
    """Write masks first and publish their JSONL index last."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if mask_dir is None:
        mask_dir = "masks" if output.stem == "predictions" else f"{output.stem}_masks"
    mask_root = Path(mask_dir)
    with _stage_masks(output, mask_root) as (staging, index):
        count = 0
        seen = set()
        with index.open("w", encoding="utf-8") as stream:
            for identifier, payload in rows:
                sample_path = Path(identifier)
                if (
                    not sample_path.parts
                    or sample_path.is_absolute()
                    or ".." in sample_path.parts
                ):
                    raise ValueError(f"Invalid sample ID: {identifier!r}")

                if sample_path in seen:
                    raise ValueError(f"Duplicate sample ID {identifier!r}")
                seen.add(sample_path)
                info = dict(payload)
                for key in ("mask", "alpha", "segment_ids"):
                    if key not in info:
                        continue
                    base = staging / mask_root
                    if key != "mask":
                        base = base / ("_" + key)
                    target = save_mask(info[key], base / sample_path)
                    info[key] = target.relative_to(staging).as_posix()
                record = {"sample_id": identifier, **metadata, field: info}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        if not count:
            raise ValueError(f"No samples to write to {output}")
    return count
