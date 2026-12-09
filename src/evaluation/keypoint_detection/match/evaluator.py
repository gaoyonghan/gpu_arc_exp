"""Validate and score one completed HPatches matching bundle."""

import json

import cv2

from src.data.keypoint_detection.hpatches import SCHEMA as MATCH_SCHEMA
from src.evaluation.keypoint_detection.match.ground_truth import load_ground_truth
from src.evaluation.keypoint_detection.match.metrics import METRICS, RANSAC, aggregate, score_pair
from src.data.keypoint_detection.io import canonical_hash, file_hash, read, require, write


def evaluate(config):
    """Score a matching run and export per-pair metrics."""
    run = config["run_dir"]
    protocol = config["protocol"]
    selected = config.get("metrics")
    if selected is None:
        selected = METRICS
    else:
        require(
            isinstance(selected, list) and bool(selected)
            and all(isinstance(name, str) and name in METRICS for name in selected),
            f"metrics must be a non-empty list drawn from {', '.join(METRICS)}",
        )
        require(len(set(selected)) == len(selected), "Duplicate metric names")
    bundle = read(run / "manifest.json")
    expected = load_ground_truth(config["ground_truth"], bundle, protocol)
    prediction_path = config["predictions"]
    completion = read(run / "completion.json")
    if completion["predictions_sha256"] != file_hash(
            prediction_path) or completion["manifest_sha256"] != file_hash(
                run / "manifest.json"):
        raise ValueError(
            "Predictions/manifest changed since inference completion")
    predictions = [
        json.loads(line) for line in prediction_path.read_text().splitlines()
        if line.strip()
    ]
    if len(predictions) != len(expected) or completion["num_pairs"] != len(
            expected):
        raise ValueError(
            "Missing/extra predictions; refusing to score partial inference")
    cv2.setNumThreads(1)
    rows = [score_pair(p, e) for p, e in zip(predictions, expected)]
    def summarize(pairs):
        summary = aggregate(pairs)
        return {
            name: value for name, value in summary.items()
            if name not in METRICS or name in selected
        }

    metrics = {
        "schema": MATCH_SCHEMA,
        "scope": "smoke" if protocol["limit_pairs"] else "full",
        "dataset": "HPatches",
        "protocol_sha256": canonical_hash(protocol),
        "metric_units": "fractions in [0,1]; multiply by 100 for percent",
        "matching_error":
        "forward GT homography transfer error in original image1 pixels",
        "homography_error":
        "mean estimated-vs-GT projected four image0 corner distance in original image1 pixels",
        "ransac": RANSAC,
        "opencv_version": cv2.__version__,
        "overall": summarize(rows),
        "groups": {
            g: summarize([r for r in rows if r["group"] == g])
            for g in ("illumination", "viewpoint")
            if any(r["group"] == g for r in rows)
        },
        "timing": completion["timing"],
        "protocol": protocol
    }
    write(config["output"].with_name("pair_metrics.json"), rows)
    return metrics
