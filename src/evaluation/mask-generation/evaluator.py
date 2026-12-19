"""Evaluate mask predictions using the shared evaluation config fields."""
import json
from pathlib import Path

from .ground_truth import decode_mask
from .metrics import score_pairs


def read_rows(path):
    rows = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row["sample_id"])
            if key in rows:
                raise ValueError(f"Duplicate sample ID: {key}")
            rows[key] = row
    return rows


def _pairs(targets, predictions):
    for key, target in targets.items():
        truth = decode_mask(target["target"])
        prediction = decode_mask(predictions[key]["prediction"])
        if isinstance(truth, list) != isinstance(prediction, list):
            raise ValueError(f"Mask type mismatch for {key}")
        if "valid" in target:
            valid = decode_mask(target["valid"])
            if isinstance(truth, list) or truth.shape != valid.shape or prediction.shape != valid.shape:
                raise ValueError(f"Invalid pixel mask shape for {key}")
            truth = truth & valid
            prediction = prediction & valid
        yield {
            "sample_id": key,
            "truth": truth,
            "prediction": prediction,
            "group": target.get("group", key),
        }


def evaluate(config):
    metrics = config.get("metrics", ["miou"])
    if metrics != ["miou"]:
        raise ValueError(f'Unsupported mask metrics: {metrics!r}. Expected ["miou"].')

    targets = read_rows(config["ground_truth"])
    predictions = read_rows(config["predictions"])
    if not targets or targets.keys() != predictions.keys():
        missing = len(targets.keys() - predictions.keys())
        extra = len(predictions.keys() - targets.keys())
        raise ValueError(f"Prediction/GT membership mismatch, missing={missing}, extra={extra}")

    return {
        "benchmark": config["benchmark"],
        **score_pairs(_pairs(targets, predictions)),
        "ground_truth_samples": len(targets),
        "prediction_samples": len(predictions),
    }
