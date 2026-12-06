import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.segmentation.benchmarks import cityscapes
from src.evaluation.segmentation.metrics import count_pixels, pixel_iou
from src.evaluation.segmentation.region_ap import AP_METRICS, RegionAveragePrecision

IGNORE_ID = 255
BENCHMARKS = {
    "cityscapes": (cityscapes.CLASS_NAMES, None),
    "binary": ({0: "background", 1: "foreground"}, 1),
}


def _read_mask_index(path, field):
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
            index[identifier] = path.parent / record[field]["mask"]
    return index


def _read_mask(path):
    with Image.open(path) as image:
        return np.asarray(image).reshape(image.height, image.width)


def evaluate(config):
    """Match independently generated indexes and evaluate aligned pixel masks."""
    benchmark = config["benchmark"]
    classes, foreground_id = BENCHMARKS[benchmark]

    iou_metric = "mIoU" if foreground_id is None else "IoU"
    metrics = config.get("metrics", (iou_metric, *AP_METRICS))

    targets = _read_mask_index(config["ground_truth"], "target")
    predictions = _read_mask_index(config["predictions"], "predictions")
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

    class_count = len(classes)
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
        target = _read_mask(targets[identifier])
        prediction = _read_mask(predictions[identifier])
        if benchmark == "cityscapes":
            target = cityscapes.decode_target(target)
        valid = target != IGNORE_ID

        confusion += count_pixels(prediction, target, valid, class_count)
        if region_ap is not None:
            region_ap.add(prediction, target, valid)

    scores, per_class = pixel_iou(confusion, foreground_id)
    if region_ap is not None:
        scores.update(region_ap.scores())
    result = {
        "benchmark": benchmark,
        "coverage": {
            "scored_samples": len(paired),
            "ground_truth_samples": len(targets),
            "prediction_samples": len(predictions),
            "missing_predictions": missing,
            "unexpected_predictions": unexpected,
        },
        "metrics": {metric: scores[metric] for metric in metrics},
        "per_class_iou": {
            name: per_class[class_id] for class_id, name in classes.items()
        },
    }
    if region_ap is not None:
        result["mask_ap_protocol"] = "class_region_ap_v1"
    return result
