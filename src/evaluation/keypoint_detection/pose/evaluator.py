"""Validate and score one completed COCO pose bundle."""

import importlib.metadata
import math

from src.evaluation.keypoint_detection.pose.ground_truth import load_ground_truth
from src.evaluation.keypoint_detection.pose.metrics import METRICS, score_keypoints
from src.data.keypoint_detection.io import file_hash, read, require


def evaluate(config):
    """Score a pose run using the task evaluation configuration."""
    bundle = config["run_dir"]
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
    prediction_path = config["predictions"]
    require(
        protocol["state"] == "completed"
        and protocol["task"] == "coco_pose_gt_boxes",
        "Inference is incomplete or protocol task differs",
    )
    require(
        file_hash(prediction_path) == protocol["predictions_sha256"],
        "Prediction hash mismatch",
    )
    annotation_path, annotation, joint_indices, expected = load_ground_truth(
        config["ground_truth"], protocol)
    predictions = read(prediction_path)
    lookup = {a["id"]: a for a in expected}
    ids = [p["annotation_id"] for p in predictions]
    require(
        len(ids) == len(set(ids)) == len(expected) and set(ids) == set(lookup),
        "Prediction and GT instance coverage differ")
    for prediction in predictions:
        target = lookup[prediction["annotation_id"]]
        require(
            prediction["image_id"] == target["image_id"]
            and prediction["category_id"] == 1, "Image/category mismatch")
        keypoints = prediction["keypoints"]
        require(
            len(keypoints) == len(joint_indices) * 3
            and all(math.isfinite(v) for v in keypoints),
            "Expected finite keypoints in the declared joint subset")
        require(math.isfinite(prediction["score"]), "Invalid instance score")
    require(protocol["timing"]["timed_instances"] == len(expected),
            "Timing coverage differs")
    metrics = score_keypoints(annotation_path, annotation, predictions,
                              protocol["image_ids"], joint_indices)
    result = dict(
        task="coco_pose_gt_boxes",
        benchmark=protocol.get("benchmark", "COCO17_GT_boxes"),
        model=protocol["model"],
        metric_unit="fraction",
        metrics={name: metrics[name] for name in selected},
        timing=protocol["timing"],
        scope=dict(images=len(protocol["image_ids"]), instances=len(expected)),
        protocol_sha256=file_hash(bundle / "protocol.json"),
        evaluator=dict(name="pycocotools.COCOeval",
                       version=importlib.metadata.version("pycocotools")),
        qualification=
        ("COCO upper-body13; GT-person crop plus detector alignment ROI; no flip test"
         if len(joint_indices) == 13 else
         "COCO17; GT boxes; single-scale; no flip test; no pose NMS"),
        limitations=[
            "Uses GT person crops; full-scene detector quality is unmeasured."
        ] + ([
            "Only COCO upper-body13 joints are supported; AP is not directly comparable with COCO17."
        ] if len(joint_indices) == 13 else []))
    return result
