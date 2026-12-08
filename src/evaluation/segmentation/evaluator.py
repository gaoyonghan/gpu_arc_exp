import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import load_json
from src.evaluation.segmentation.benchmarks import cityscapes, prepare_ground_truth
from src.evaluation.segmentation.instance_ap import score_instances
from src.evaluation.segmentation.metrics import count_pixels, pixel_iou
from src.evaluation.segmentation.region_ap import AP_METRICS, RegionAveragePrecision
from src.lineages.segmentation.components.masks import (
    decode_array,
    lock_mask_directories,
)

IGNORE_ID = 255
BINARY_CLASSES = {0: "background", 1: "foreground"}
BENCHMARKS = {
    "cityscapes": (cityscapes.CLASS_NAMES, None),
    "binary": (BINARY_CLASSES, 1),
    "ppm100": (BINARY_CLASSES, 1),
}
INSTANCE_CLASSES = {"pothole": {0: "pothole"}}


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


def _read_mask(path):
    if path.suffix == ".json":
        return decode_array(load_json(path))
    with Image.open(path) as image:
        return np.asarray(image).reshape(image.height, image.width)


def _read_instances(record, root):
    if "mask" in record:
        return load_json(root / record["mask"])
    return record


def _classes(categories):
    return {int(key): value for key, value in categories.items()}


def _score_pixels(config, targets, predictions, paired, reference):
    benchmark = config["benchmark"]
    if "categories" in reference:
        classes = _classes(reference["categories"])
        foreground_id = reference.get("foreground_id")
    else:
        classes, foreground_id = BENCHMARKS[benchmark]
    iou_metric = "mIoU" if foreground_id is None else "IoU"
    metrics = config.get("metrics", (iou_metric, *AP_METRICS))
    targets_root = Path(config["ground_truth"]).parent
    predictions_root = Path(config["predictions"]).parent
    class_ids = sorted(classes)
    dense_ids = {category: index for index, category in enumerate(class_ids)}
    void_index = len(class_ids)
    lookup = np.full(max(IGNORE_ID, max(class_ids)) + 1, void_index, dtype=np.int32)
    lookup[class_ids] = np.arange(void_index)
    class_count = void_index + 1
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    region_ap = None
    if any(metric in AP_METRICS for metric in metrics):
        ap_classes = (
            classes
            if foreground_id is None
            else {foreground_id: classes[foreground_id]}
        )
        region_ap = RegionAveragePrecision(ap_classes)
    for identifier in paired:
        target_path = targets_root / targets[identifier]["mask"]
        target = _read_mask(target_path)
        prediction = _read_mask(predictions_root / predictions[identifier]["mask"])
        # Earlier Cityscapes indexes reference the dataset's raw label IDs.
        if benchmark == "cityscapes" and target_path.suffix != ".json":
            target = cityscapes.decode_target(target)
        valid = target != IGNORE_ID

        confusion += count_pixels(
            lookup[prediction], lookup[target], valid, class_count
        )
        if region_ap is not None:
            if target.ndim == 2:
                region_ap.add(prediction, target, valid)
            else:
                for prediction_slice, target_slice, valid_slice in zip(
                    prediction, target, valid, strict=True
                ):
                    region_ap.add(prediction_slice, target_slice, valid_slice)

    scores, per_class = pixel_iou(confusion, dense_ids.get(foreground_id))
    if foreground_id is None:
        included = [
            per_class[idx] for idx in range(void_index) if per_class[idx] is not None
        ]
        scores["mIoU"] = sum(included) / len(included) if included else None
    if region_ap is not None:
        scores.update(region_ap.scores())
    result = {
        "metrics": {metric: scores[metric] for metric in metrics},
        "per_class_iou": {
            name: per_class[dense_ids[class_id]] for class_id, name in classes.items()
        },
    }
    if region_ap is not None:
        result["mask_ap_protocol"] = "class_region_ap_v1"
    return result


def evaluate(config):
    """Pair the prediction and ground-truth manifests by sample ID."""
    ground_truth = Path(config["ground_truth"])
    predictions = Path(config["predictions"])
    if "ground_truth_source" in config and not ground_truth.is_file():
        if not predictions.is_file():
            raise FileNotFoundError(predictions)
        prepare_ground_truth(config, ground_truth)
    with lock_mask_directories(ground_truth, predictions):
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
    targets_root = Path(config["ground_truth"]).parent
    predictions_root = Path(config["predictions"]).parent
    reference = targets[paired[0]]
    if "mask" in reference and Path(reference["mask"]).suffix == ".json":
        reference = _read_instances(reference, targets_root)
    samples = (
        (
            _read_instances(targets[identifier], targets_root),
            _read_instances(predictions[identifier], predictions_root),
        )
        for identifier in paired
    )
    if benchmark in INSTANCE_CLASSES or reference.get("encoding") == "coco_rle":
        classes = _classes(reference.get("categories", INSTANCE_CLASSES.get(benchmark)))
        scores = score_instances(samples, classes)
        metrics = config.get("metrics", AP_METRICS)
        result["metrics"] = {metric: scores[metric] for metric in metrics}
        result["mask_ap_protocol"] = "coco_instance_ap"
    else:
        result.update(_score_pixels(config, targets, predictions, paired, reference))
        if metrics := config.get("instance_metrics"):
            classes = _classes(reference["instance_categories"])
            scores = score_instances(samples, classes)
            result["native_instance_metrics"] = {name: scores[name] for name in metrics}
    return result
