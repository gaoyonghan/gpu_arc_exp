"""Dataset-level intersection and union on the common mask format."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from src.pipeline.segmentation import lock_mask_directories

from .benchmarks import prepare_ground_truth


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


def _read_index(path, field):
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


def _histogram(data):
    if data.dtype.kind in "bu" and data.itemsize <= 2:
        counts = np.bincount(data.ravel())
        return Counter({int(i): int(counts[i]) for i in np.flatnonzero(counts)})
    values, counts = np.unique(data, return_counts=True)
    return Counter(dict(zip(values.tolist(), counts.tolist(), strict=True)))


def _score_pixels(config, targets, predictions, paired):
    reference = targets[paired[0]]
    categories = reference.get("categories", config.get("categories", {}))
    names = {int(key): name for key, name in categories.items()}
    binary = config["benchmark"] in ("ppm100", "binary", "pothole")
    foreground = config.get(
        "foreground_id", reference.get("foreground_id", 1 if binary else None)
    )
    metrics = config.get("metrics", ["IoU" if foreground is not None else "mIoU"])
    if not metrics or set(metrics) - {"IoU", "mIoU"} or config.get("instance_metrics"):
        raise ValueError("Only IoU and mIoU are supported")
    if "IoU" in metrics and foreground is None:
        if not names:
            foreground = 1
        else:
            raise ValueError("Specify foreground_id for foreground IoU")
    ignored = config.get("ignore_index", 255)
    intersection, union = Counter(), Counter()
    for identifier in paired:
        gt = targets[identifier]
        pred = predictions[identifier]
        target = read_mask(Path(config["ground_truth"]).parent / gt["mask"])
        prediction = read_mask(Path(config["predictions"]).parent / pred["mask"])
        axes = gt.get("axes", "YX" if target.ndim == 2 else "ZYX")
        if (
            target.shape != prediction.shape
            or pred.get("axes", axes) != axes
            or target.ndim != len(axes)
        ):
            raise ValueError(f"{identifier}: target and prediction geometry differ")
        if target.dtype.kind == "f" or prediction.dtype.kind == "f":
            raise ValueError(
                "IoU requires discrete labels. Add to_mask to the postprocessing steps"
            )
        if axes == "CYX":
            ids = gt["class_ids"]
            order = pred["class_ids"]
            if (
                len(set(ids)) != len(target)
                or len(order) != len(target)
                or set(order) != set(ids)
            ):
                raise ValueError(f"{identifier}: mismatched category channels")
            for category, t in zip(ids, target, strict=True):
                p = prediction[order.index(category)]
                valid = t != ignored
                if (
                    np.any(t[valid] > 1)
                    or np.any(p > 1)
                    or np.any(t[valid] < 0)
                    or np.any(p < 0)
                ):
                    raise ValueError("CYX planes must contain binary labels")
                intersection[category] += int(
                    np.count_nonzero(valid & (t == 1) & (p == 1))
                )
                union[category] += int(np.count_nonzero(valid & ((t == 1) | (p == 1))))
        else:
            valid = target != ignored
            t, p = target[valid], prediction[valid]
            hits = _histogram(t[t == p])
            intersection.update(hits)
            union.update(_histogram(t))
            union.update(_histogram(p))
            union.subtract(hits)
    ids = sorted(names or set(union).difference({ignored}))
    scores = {
        key: intersection[key] / union[key] if union[key] else None for key in ids
    }
    present = [value for value in scores.values() if value is not None]
    available = {
        "mIoU": sum(present) / len(present) if present else None,
        "IoU": scores.get(foreground),
    }
    return {
        "metrics": {name: available[name] for name in metrics},
        "per_class_iou": {
            names.get(key, str(key)): value for key, value in scores.items()
        },
    }


def evaluate(config):
    ground_truth = Path(config["ground_truth"])
    if "ground_truth_source" in config and not ground_truth.is_file():
        prepare_ground_truth(config, ground_truth)
    with lock_mask_directories(ground_truth, config["predictions"]):
        return _evaluate(config)


def _evaluate(config):
    benchmark = config["benchmark"]
    targets = _read_index(config["ground_truth"], "target")
    predictions = _read_index(config["predictions"], "predictions")
    paired = sorted(targets.keys() & predictions.keys())
    missing = len(targets) - len(paired)
    unexpected = len(predictions) - len(paired)
    if not paired or (
        (missing or unexpected) and not config.get("allow_partial", False)
    ):
        raise ValueError(
            f"Sample coverage mismatch: {len(paired)} paired, {missing} missing "
            f"predictions, {unexpected} unexpected predictions"
        )
    result = {
        "benchmark": benchmark,
        "coverage": {
            "scored_samples": len(paired),
            "ground_truth_samples": len(targets),
            "prediction_samples": len(predictions),
            "missing_predictions": missing,
            "unexpected_predictions": unexpected,
        },
    }
    result.update(_score_pixels(config, targets, predictions, paired))
    return result
